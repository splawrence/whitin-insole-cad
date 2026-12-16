"""
Parametric CAD generator for a flat full-insole lift matching the WHITIN
insole scan footprint, strictly within the scan's length and width, and
exactly 6.825 mm tall.

Exports:
  - whitin_insole_lift.step (B-Rep CAD)
  - whitin_insole_lift.stl  (watertight mesh for 3D printing)
"""

from __future__ import annotations

import numpy as np
from build123d import (
    BuildLine,
    BuildPart,
    BuildSketch,
    Spline,
    export_step,
    export_stl,
    extrude,
    make_face,
)
from scipy.signal import savgol_filter

from generate_insole_cad import load_and_align_scan

# ---------------------------------------------------------------------------
# User-tunable parameters (millimeters)
# ---------------------------------------------------------------------------
INPUT_GLB = "insole_scan.glb"
OUTPUT_STEP = "whitin_insole_lift.step"
OUTPUT_STL = "whitin_insole_lift.stl"

SCAN_LENGTH_MM = 196.85    # 7.75 in (7 3/4") from tape-measure reference
LIFT_HEIGHT_MM = 6.825     # Exact requested lift height
PERIMETER_INSET_MM = 0.8   # Inset inside scan perimeter so lift never exceeds scan L/W
N_ANGULAR = 120            # Angular samples around perimeter


def extract_polar_footprint(pts: np.ndarray, inset_mm: float) -> np.ndarray:
    """Extract a smooth 2D perimeter strictly inside the scan's (X, Y) footprint."""
    xy = pts[:, :2]
    cx, cy = xy.mean(axis=0)
    dx = xy[:, 0] - cx
    dy = xy[:, 1] - cy
    angles = np.arctan2(dy, dx)
    radii = np.hypot(dx, dy)

    thetas = np.linspace(-np.pi, np.pi, N_ANGULAR, endpoint=False)
    half_wedge = np.deg2rad(2.5)

    r_outer = np.zeros(N_ANGULAR)
    for i, th in enumerate(thetas):
        diff = np.abs((angles - th + np.pi) % (2 * np.pi) - np.pi)
        in_wedge = radii[diff <= half_wedge]
        r_outer[i] = np.percentile(in_wedge, 96.0)

    # Smooth periodically and inset strictly inside scan boundary
    r_smooth = savgol_filter(r_outer, 9, 2, mode="wrap")
    r_inset = np.minimum(r_smooth, r_outer) - inset_mm

    loop_x = cx + r_inset * np.cos(thetas)
    loop_y = cy + r_inset * np.sin(thetas)

    # Hard-clamp to scan bounding box minus inset
    loop_x = np.clip(loop_x, xy[:, 0].min() + inset_mm, xy[:, 0].max() - inset_mm)
    loop_y = np.clip(loop_y, xy[:, 1].min() + inset_mm, xy[:, 1].max() - inset_mm)

    return np.column_stack([loop_x, loop_y])


def build_lift_solid(loop_xy: np.ndarray):
    """Extrude a smooth periodic B-spline face to exact LIFT_HEIGHT_MM."""
    loop_pts = [(float(x), float(y)) for x, y in loop_xy]
    with BuildPart() as part:
        with BuildSketch():
            with BuildLine():
                Spline(loop_pts, periodic=True)
            make_face()
        extrude(amount=LIFT_HEIGHT_MM)
    return part.part


def main():
    print(f"Loading {INPUT_GLB} at {SCAN_LENGTH_MM:.2f} mm...")
    pts = load_and_align_scan(INPUT_GLB, SCAN_LENGTH_MM)
    scan_x_min, scan_x_max = float(pts[:, 0].min()), float(pts[:, 0].max())
    scan_y_min, scan_y_max = float(pts[:, 1].min()), float(pts[:, 1].max())

    loop_xy = extract_polar_footprint(pts, PERIMETER_INSET_MM)
    solid = build_lift_solid(loop_xy)

    bb = solid.bounding_box()
    lift_len = bb.max.X - bb.min.X
    lift_wid = bb.max.Y - bb.min.Y
    lift_h = bb.max.Z - bb.min.Z

    print(
        f"Scan bounds (mm): L={scan_x_max - scan_x_min:.3f}, W={scan_y_max - scan_y_min:.3f}"
    )
    print(
        f"Lift bounds (mm): X=[{bb.min.X:.3f}, {bb.max.X:.3f}] (L={lift_len:.3f}), "
        f"Y=[{bb.min.Y:.3f}, {bb.max.Y:.3f}] (W={lift_wid:.3f}), "
        f"Z=[{bb.min.Z:.3f}, {bb.max.Z:.3f}] (H={lift_h:.3f})"
    )
    print(f"Valid solid: {solid.is_valid}, Volume: {solid.volume / 1000.0:.2f} cm^3")

    assert lift_len <= (scan_x_max - scan_x_min) + 1e-6, "Lift exceeds scan length!"
    assert lift_wid <= (scan_y_max - scan_y_min) + 1e-6, "Lift exceeds scan width!"
    assert abs(lift_h - LIFT_HEIGHT_MM) < 1e-4, f"Height mismatch: {lift_h}"

    export_step(solid, OUTPUT_STEP)
    export_stl(solid, OUTPUT_STL, tolerance=0.02, angular_tolerance=0.05)
    print(f"Exported {OUTPUT_STEP} and {OUTPUT_STL}")


if __name__ == "__main__":
    main()
