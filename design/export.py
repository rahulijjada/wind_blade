"""Export blade geometry and results (STL for FreeCAD / any CAD or 3D-print tool)."""
import numpy as np
from design.blade_geometry import blade_mesh


def stl_ascii(params, n_span=60, n_chord=40, name=None):
    """Return the blade as an ASCII STL string (units: metres)."""
    verts, faces = blade_mesh(params, n_span, n_chord)
    tri = verts[faces]                                   # (F, 3, 3)
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-18)
    solid = (name or params.name).replace(" ", "_")
    out = [f"solid {solid}"]
    for nn, t in zip(n, tri):
        out.append(f"  facet normal {nn[0]:.6e} {nn[1]:.6e} {nn[2]:.6e}")
        out.append("    outer loop")
        for v in t:
            out.append(f"      vertex {v[0]:.6e} {v[1]:.6e} {v[2]:.6e}")
        out.append("    endloop")
        out.append("  endfacet")
    out.append(f"endsolid {solid}")
    return "\n".join(out) + "\n"


def save_stl(params, path, **kw):
    with open(path, "w") as f:
        f.write(stl_ascii(params, **kw))
    return path


def section_table(params, n=30):
    """Chord / twist / thickness per station as a Pandas DataFrame (for CSV export)."""
    import pandas as pd
    from design.blade_geometry import distributions
    d = distributions(params, n)
    return pd.DataFrame({"radius_m": d["r"], "span_fraction": d["x"],
                         "chord_m": d["chord"], "twist_deg": d["twist"],
                         "thickness_ratio": d["thickness"]})
