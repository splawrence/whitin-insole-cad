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
N_ANGULAR = 360            # Dense initial angular samples around perimeter
N_CURVE_PTS = 180          # Uniform arc-length points for final periodic B-spline
FOURIER_CUTOFF = 7.0       # Gaussian low-pass cutoff harmonic (lower = smoother)


def _resample_closed_arc_length(pts: np.ndarray, n_pts: int) -> np.ndarray:
    """Resample a closed 2D polygon at uniform arc-length intervals."""
    closed = np.vstack([pts, pts[0]])
    diffs = np.diff(closed, axis=0)
    seg_len = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_s = np.concatenate([[0.0], np.cumsum(seg_len)])
    total_s = cum_s[-1]
    s_new = np.linspace(0.0, total_s, n_pts, endpoint=False)
    x_new = np.interp(s_new, cum_s, closed[:, 0])
    y_new = np.interp(s_new, cum_s, closed[:, 1])
    return np.column_stack([x_new, y_new])


def _gaussian_fourier_smooth(pts: np.ndarray, cutoff: float) -> np.ndarray:
    """Smooth a closed 2D curve with a Gaussian-tapered Fourier low-pass filter."""
    n = len(pts)
    freqs = np.fft.rfftfreq(n, d=1.0 / n)  # harmonic index k = 0, 1, ..., n//2
    weights = np.exp(-0.5 * (freqs / cutoff) ** 2)
    x_smooth = np.fft.irfft(np.fft.rfft(pts[:, 0]) * weights, n=n)
    y_smooth = np.fft.irfft(np.fft.rfft(pts[:, 1]) * weights, n=n)
    return np.column_stack([x_smooth, y_smooth])


def _inset_closed_curve(pts: np.ndarray, inset_mm: float) -> np.ndarray:
    """Offset a smooth closed CCW/CW 2D curve inward along its unit normal."""
    # Ensure counter-clockwise orientation so inward normal is (-ty, tx)
    x, y = pts[:, 0], pts[:, 1]
    signed_area = 0.5 * np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)
    if signed_area < 0:
        pts = pts[::-1]

    prev_pts = np.roll(pts, 1, axis=0)
    next_pts = np.roll(pts, -1, axis=0)
    tangent = next_pts - prev_pts
    t_norm = np.hypot(tangent[:, 0], tangent[:, 1])[:, None]
    tangent = tangent / np.maximum(t_norm, 1e-12)
    inward_normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    return pts + inset_mm * inward_normal


def extract_polar_footprint(pts: np.ndarray, inset_mm: float) -> np.ndarray:
    """Extract a C-infinity smooth 2D perimeter strictly inside the scan's (X, Y) footprint."""
    xy = pts[:, :2]
    cx, cy = xy.mean(axis=0)
    dx = xy[:, 0] - cx
    dy = xy[:, 1] - cy
    angles = np.arctan2(dy, dx)
    radii = np.hypot(dx, dy)

    thetas = np.linspace(-np.pi, np.pi, N_ANGULAR, endpoint=False)
    half_wedge = np.deg2rad(2.0)

    r_outer = np.zeros(N_ANGULAR)
    for i, th in enumerate(thetas):
        diff = np.abs((angles - th + np.pi) % (2 * np.pi) - np.pi)
        in_wedge = radii[diff <= half_wedge]
        r_outer[i] = np.percentile(in_wedge, 96.0)

    raw_xy = np.column_stack([cx + r_outer * np.cos(thetas), cy + r_outer * np.sin(thetas)])

    # Resample uniformly by arc length, smooth in Fourier space, then inset along normal
    uniform_xy = _resample_closed_arc_length(raw_xy, N_CURVE_PTS)
    smooth_xy = _gaussian_fourier_smooth(uniform_xy, FOURIER_CUTOFF)
    inset_xy = _inset_closed_curve(smooth_xy, inset_mm)

    # Smoothly scale each axis toward centroid only if any point exceeds scan bounds - inset
    x_lo, x_hi = xy[:, 0].min() + inset_mm, xy[:, 0].max() - inset_mm
    y_lo, y_hi = xy[:, 1].min() + inset_mm, xy[:, 1].max() - inset_mm
    center = inset_xy.mean(axis=0)
    rel = inset_xy - center
    sx = 1.0
    if rel[:, 0].min() < 0:
        sx = min(sx, (x_lo - center[0]) / rel[:, 0].min())
    if rel[:, 0].max() > 0:
        sx = min(sx, (x_hi - center[0]) / rel[:, 0].max())
    sy = 1.0
    if rel[:, 1].min() < 0:
        sy = min(sy, (y_lo - center[1]) / rel[:, 1].min())
    if rel[:, 1].max() > 0:
        sy = min(sy, (y_hi - center[1]) / rel[:, 1].max())
    inset_xy[:, 0] = center[0] + sx * rel[:, 0]
    inset_xy[:, 1] = center[1] + sy * rel[:, 1]

    return inset_xy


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
    export_stl(solid, OUTPUT_STL, tolerance=0.01, angular_tolerance=0.02)
    print(f"Exported {OUTPUT_STEP} and {OUTPUT_STL}")


if __name__ == "__main__":
    main()
