"""
Parametric CAD generator for the KIRI Engine WHITIN insole scan.
Reads `insole_scan.glb`, aligns it to anatomical/table coordinates, extracts a
clean upper surface and outer contour, and builds a watertight B-Rep solid
using build123d (OpenCASCADE), exporting STEP and STL files.
"""

from __future__ import annotations

import numpy as np
import trimesh
from scipy.interpolate import RectBivariateSpline, UnivariateSpline
from scipy.signal import savgol_filter

from build123d import (
    BuildLine,
    BuildPart,
    Face,
    Plane,
    Polyline,
    Solid,
    Spline,
    Wire,
    export_step,
    export_stl,
    loft,
    make_face,
)

# ---------------------------------------------------------------------------
# User-tunable CAD parameters (millimeters)
# ---------------------------------------------------------------------------
INPUT_GLB = "insole_scan.glb"
OUTPUT_STEP = "whitin_insole.step"
OUTPUT_STL = "whitin_insole.stl"

TARGET_LENGTH_MM = 196.85  # Overall insole length: 7.75 in (7 3/4")
BASE_THICKNESS_MM = 3.5    # Nominal footbed thickness at ball/heel center
FLAT_BOTTOM = False        # True = completely flat Z=0 bottom; False = follows toe spring
N_STATIONS = 22            # Longitudinal loft stations
N_TRANSVERSE = 15          # Transverse points across top surface per station


def load_and_align_scan(glb_path: str, target_length_mm: float) -> np.ndarray:
    """Load GLB mesh, align X=length (heel->toe), Y=width, Z=up, and scale."""
    scene = trimesh.load(glb_path)
    mesh = scene.to_geometry() if isinstance(scene, trimesh.Scene) else scene
    pts = np.asarray(mesh.vertices, dtype=float).copy()
    pts -= pts.mean(axis=0)

    # Initial PCA alignment
    _, _, vt = np.linalg.svd(pts)
    p = pts @ vt.T

    # Ensure +Z is up (heel cup rim extends further from median than flat bottom)
    if (np.percentile(p[:, 2], 95) - np.median(p[:, 2])) < (
        np.median(p[:, 2]) - np.percentile(p[:, 2], 5)
    ):
        p[:, 2] *= -1

    # Ensure heel (narrower) is at -X and toe (wider) is at +X
    if np.ptp(p[p[:, 0] < 0, 1]) > np.ptp(p[p[:, 0] > 0, 1]):
        p[:, 0] *= -1
        p[:, 1] *= -1

    p[:, 0] -= p[:, 0].min()
    p *= target_length_mm / p[:, 0].max()

    # Refine leveling using the central footbed (X in [30, 180] scaled, |Y| < 12)
    x_lo, x_hi = 0.11 * target_length_mm, 0.68 * target_length_mm
    fb = p[(p[:, 0] >= x_lo) & (p[:, 0] <= x_hi) & (np.abs(p[:, 1]) < 12.0)]
    A = np.c_[fb[:, 0], fb[:, 1], np.ones(len(fb))]
    c, _, _, _ = np.linalg.lstsq(A, fb[:, 2], rcond=None)

    normal = np.array([-c[0], -c[1], 1.0])
    normal /= np.linalg.norm(normal)
    x_axis = np.array([1.0, 0.0, c[0]])
    x_axis /= np.linalg.norm(x_axis)
    y_axis = np.cross(normal, x_axis)
    p = p @ np.column_stack([x_axis, y_axis, normal])

    p[:, 0] -= p[:, 0].min()
    p *= target_length_mm / p[:, 0].max()

    # Set central footbed top surface to BASE_THICKNESS_MM
    fb_after = p[(p[:, 0] >= x_lo) & (p[:, 0] <= x_hi) & (np.abs(p[:, 1]) < 12.0)]
    p[:, 2] -= np.median(fb_after[:, 2]) - BASE_THICKNESS_MM
    return p


def extract_cross_sections(p: np.ndarray, target_length_mm: float):
    """
    Extract smoothed left/right boundary curves and upper surface Z(x, y)
    at N_STATIONS longitudinal positions.
    """
    # Sample interior stations avoiding extreme tip noise, then cap ends cleanly
    x_raw = np.linspace(0.02 * target_length_mm, 0.98 * target_length_mm, N_STATIONS)
    dx = (x_raw[1] - x_raw[0]) * 0.85

    y_left_raw = np.zeros(N_STATIONS)
    y_right_raw = np.zeros(N_STATIONS)
    z_grid_raw = np.zeros((N_STATIONS, N_TRANSVERSE))
    u_vals = np.linspace(-1.0, 1.0, N_TRANSVERSE)

    for i, x0 in enumerate(x_raw):
        band = p[np.abs(p[:, 0] - x0) <= dx]
        if len(band) < 10:
            raise RuntimeError(f"Too few points at X={x0:.1f} mm")

        # Keep upper-surface points (filter out photogrammetry table skirt)
        yl = np.percentile(band[:, 1], 1.5)
        yr = np.percentile(band[:, 1], 98.5)
        y_left_raw[i] = yl
        y_right_raw[i] = yr

        # Bin across width to get upper envelope Z(u)
        y_edges = np.linspace(yl, yr, N_TRANSVERSE + 1)
        z_row = np.full(N_TRANSVERSE, np.nan)
        for j in range(N_TRANSVERSE):
            # Wider search window near edges
            in_bin = band[(band[:, 1] >= y_edges[j] - 1.5) & (band[:, 1] <= y_edges[j + 1] + 1.5)]
            if len(in_bin) > 0:
                # 85th percentile captures top surface while rejecting outliers & skirt
                z_row[j] = np.percentile(in_bin[:, 2], 85)

        # Interpolate any empty transverse bins
        valid = ~np.isnan(z_row)
        z_row = np.interp(u_vals, u_vals[valid], z_row[valid])
        z_grid_raw[i] = z_row

    # Smooth longitudinal boundaries and surface grid
    win = min(7, N_STATIONS if N_STATIONS % 2 == 1 else N_STATIONS - 1)
    y_left = savgol_filter(y_left_raw, win, 2)
    y_right = savgol_filter(y_right_raw, win, 2)

    z_smooth = savgol_filter(z_grid_raw, win, 2, axis=0)
    z_smooth = savgol_filter(z_smooth, 5, 2, axis=1)

    return x_raw, y_left, y_right, u_vals, z_smooth


def build_insole_solid(
    x_stations: np.ndarray,
    y_left: np.ndarray,
    y_right: np.ndarray,
    u_vals: np.ndarray,
    z_top: np.ndarray,
) -> Solid:
    """Build a watertight B-Rep solid by lofting closed YZ cross-section wires."""
    wires = []
    center_idx = len(u_vals) // 2

    for i, x0 in enumerate(x_stations):
        yl = float(y_left[i])
        yr = float(y_right[i])
        ys = yl + (u_vals + 1.0) * 0.5 * (yr - yl)
        zs = z_top[i].copy()

        # Bottom Z at this station: flat Z=0 through heel/arch/ball, toe spring only in forefoot
        z_center = float(zs[center_idx])
        if FLAT_BOTTOM or x0 <= 0.68 * TARGET_LENGTH_MM:
            z_bot = 0.0
        else:
            z_bot = max(0.0, z_center - BASE_THICKNESS_MM)

        # Ensure top is always strictly above bottom (at least 1.5 mm)
        zs = np.maximum(zs, z_bot + 1.5)

        # Slight inward draft on bottom edge for clean outer wall bevel
        width = yr - yl
        inset = min(2.0, 0.05 * width)
        yl_bot = yl + inset
        yr_bot = yr - inset

        top_pts = [(float(x0), float(y), float(z)) for y, z in zip(ys, zs)]

        with BuildLine() as prof:
            Spline(top_pts)
            Polyline(
                top_pts[-1],
                (float(x0), float(yr_bot), float(z_bot)),
                (float(x0), float(yl_bot), float(z_bot)),
                top_pts[0],
            )
        wires.append(prof.wire())

    # Add smooth rounded end caps at heel (X=0.5) and toe (X=L-0.5)
    def make_cap_wire(x_pos: float, y_center: float, z_edge: float, z_mid: float, z_b: float, half_w: float) -> Wire:
        top_pts = [
            (x_pos, y_center - half_w, max(z_edge, z_b + 1.5)),
            (x_pos, y_center, max(z_mid, z_b + 1.8)),
            (x_pos, y_center + half_w, max(z_edge, z_b + 1.5)),
        ]
        with BuildLine() as cap:
            Spline(top_pts)
            Polyline(
                top_pts[-1],
                (x_pos, y_center + half_w * 0.75, z_b),
                (x_pos, y_center - half_w * 0.75, z_b),
                top_pts[0],
            )
        return cap.wire()

    heel_y = 0.5 * (y_left[0] + y_right[0])
    heel_edge_z = 0.5 * (float(z_top[0, 0]) + float(z_top[0, -1]))
    heel_cap = make_cap_wire(
        0.5, float(heel_y), heel_edge_z, float(z_top[0, center_idx]), 0.0,
        half_w=min(12.0, 0.25 * (float(y_right[0]) - float(y_left[0]))),
    )

    toe_y = 0.5 * (y_left[-1] + y_right[-1])
    toe_zb = 0.0 if FLAT_BOTTOM else max(0.0, float(z_top[-1, center_idx]) - BASE_THICKNESS_MM)
    toe_edge_z = 0.5 * (float(z_top[-1, 0]) + float(z_top[-1, -1]))
    toe_cap = make_cap_wire(
        TARGET_LENGTH_MM - 0.5, float(toe_y), toe_edge_z, float(z_top[-1, center_idx]), toe_zb,
        half_w=min(14.0, 0.25 * (float(y_right[-1]) - float(y_left[-1]))),
    )

    all_wires = [heel_cap] + wires + [toe_cap]
    return Solid.loft(all_wires, ruled=False)


def main():
    print(f"Loading {INPUT_GLB} and scaling to {TARGET_LENGTH_MM:.1f} mm...")
    pts = load_and_align_scan(INPUT_GLB, TARGET_LENGTH_MM)

    print("Extracting smoothed cross-sections...")
    x_st, y_l, y_r, u_vals, z_top = extract_cross_sections(pts, TARGET_LENGTH_MM)

    print("Building B-Rep solid with build123d...")
    solid = build_insole_solid(x_st, y_l, y_r, u_vals, z_top)

    bb = solid.bounding_box()
    print(
        f"Solid bounding box (mm): X=[{bb.min.X:.2f}, {bb.max.X:.2f}], "
        f"Y=[{bb.min.Y:.2f}, {bb.max.Y:.2f}], Z=[{bb.min.Z:.2f}, {bb.max.Z:.2f}]"
    )
    print(f"Valid solid: {solid.is_valid}, Volume: {solid.volume / 1000.0:.2f} cm^3")

    export_step(solid, OUTPUT_STEP)
    export_stl(solid, OUTPUT_STL, tolerance=0.05, angular_tolerance=0.1)
    print(f"Exported {OUTPUT_STEP} and {OUTPUT_STL}")


if __name__ == "__main__":
    main()
