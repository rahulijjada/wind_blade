"""
FIRST MILESTONE: generate three parameterised blades and view them in 3D.
Run:  python milestone1_three_blades.py
Output: results/three_blades.html (open in your browser - rotate/zoom with the mouse)
        results/<name>.stl for each blade
"""
from pathlib import Path
from config import OperatingConditions
from design.blade_generator import preset_designs
from design.export import save_stl

ops = OperatingConditions()
designs = preset_designs(ops.rotor_radius, ops.hub_radius)
out = Path("results"); out.mkdir(exist_ok=True)

for d in designs:
    print(f"{d.name:20s} chord root/max/tip = {d.chord_root:.2f}/{d.chord_max:.2f}/{d.chord_tip:.2f} m, "
          f"twist root/tip = {d.twist_root:.0f}/{d.twist_tip:.0f} deg")
    save_stl(d, out / f"{d.name.replace(' ', '_')}.stl")

try:
    from visualization.blade_3d import blade_figure
    fig = blade_figure(designs, "side_by_side")
    fig.write_html(out / "three_blades.html")
    print("Saved results/three_blades.html - open it in your browser.")
    fig.show()
except ImportError:
    print("Plotly is not installed: run  pip install -r requirements.txt  to see the 3D view.")
