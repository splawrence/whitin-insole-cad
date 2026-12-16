# WHITIN Insole CAD & 6.825 mm Full Insole Lift

Parametric B-Rep CAD models (`.step`) and watertight 3D-printable meshes (`.stl`) generated from a KIRI Engine 3D photo scan of a WHITIN barefoot insole (`7.75 in` / `196.85 mm` length).

## Files

- **`whitin_insole_lift.step`** / **`whitin_insole_lift.stl`** — Flat full-insole lift, **`6.825 mm`** tall, inset `0.8 mm` inside the scan perimeter (`194.065 mm × 81.726 mm × 6.825 mm`, `85.86 cm³`).
- **`whitin_insole.step`** / **`whitin_insole.stl`** — Reconstructed watertight B-Rep CAD model of the scanned WHITIN insole (`195.95 mm × 83.45 mm × 15.23 mm`, `62.95 cm³`).
- **`generate_insole_lift.py`** — `build123d` script that extracts the polar perimeter from `insole_scan.glb` and extrudes the `6.825 mm` lift.
- **`generate_insole_cad.py`** — `build123d` script that aligns the scan and lofts the contoured insole solid.
- **`insole_scan.glb`** / **`insole_cover.jpg`** — Source KIRI Engine scan and cover image.
- **`lift_preview.png`** / **`cad_preview.png`** — Verification renders.

## Regenerating

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe trimesh numpy scipy matplotlib pillow build123d DracoPy
.venv/Scripts/python.exe generate_insole_cad.py
.venv/Scripts/python.exe generate_insole_lift.py
```
