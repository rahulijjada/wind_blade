"""Interactive 3D blade views (Plotly). Rotate with the mouse, scroll to zoom."""
import numpy as np
import plotly.graph_objects as go
from design.blade_geometry import blade_mesh, naca4_contour, distributions, \
    chord_distribution, twist_distribution, thickness_distribution

PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]


def blade_figure(designs, layout="side_by_side", opacity=0.9, height=600):
    """
    designs : list of BladeParams.
    layout  : 'side_by_side' (shifted along X) or 'overlay' (same place, transparent).
    """
    fig = go.Figure()
    gap = 0.0
    for k, p in enumerate(designs):
        verts, faces = blade_mesh(p, n_span=50, n_chord=30)
        shift = k * 1.6 * max(d.chord_max for d in designs) if layout == "side_by_side" else 0.0
        fig.add_trace(go.Mesh3d(
            x=verts[:, 0] + shift, y=verts[:, 1], z=verts[:, 2],
            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
            color=PALETTE[k % len(PALETTE)], opacity=opacity if layout == "side_by_side" else 0.5,
            flatshading=False, name=p.name, showlegend=True,
            lighting=dict(ambient=0.5, diffuse=0.8, specular=0.3)))
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=30, b=0),
        scene=dict(aspectmode="data",
                   xaxis_title="X: rotation dir (m)", yaxis_title="Y: wind dir (m)",
                   zaxis_title="Z: span (m)"),
        legend=dict(orientation="h"), title="Blade geometry (units: metres)")
    return fig


def section_figure(params, fractions=(0.0, 0.2, 0.4, 0.6, 0.8, 1.0)):
    """2D airfoil cross-sections at several span positions (true chord and twist)."""
    fig = go.Figure()
    for k, x in enumerate(fractions):
        c = float(chord_distribution(params, x))
        tw = np.radians(float(twist_distribution(params, x)) + params.pitch)
        t = float(thickness_distribution(params, x))
        cont = naca4_contour(params.camber, params.camber_pos, t, 60)
        u, v = (cont[:, 0] - 0.25) * c, cont[:, 1] * c
        X = -u * np.cos(tw) + v * np.sin(tw)
        Y = u * np.sin(tw) + v * np.cos(tw)
        r = params.hub_radius + x * params.blade_length
        fig.add_trace(go.Scatter(x=np.append(X, X[0]), y=np.append(Y, Y[0]), mode="lines",
                                 name=f"r = {r:.1f} m", fill="toself", opacity=0.5,
                                 line=dict(color=PALETTE[k % len(PALETTE)])))
    fig.update_layout(height=450, title=f"Airfoil sections - {params.name} (looking down the blade)",
                      xaxis=dict(title="X (m)", scaleanchor="y"), yaxis_title="Y (m)",
                      margin=dict(l=0, r=0, t=40, b=0))
    return fig


def distribution_figure(designs):
    """Chord, twist and thickness along the span for several designs."""
    from plotly.subplots import make_subplots
    fig = make_subplots(rows=1, cols=3, subplot_titles=("Chord (m)", "Twist (deg)", "Thickness / chord"))
    for k, p in enumerate(designs):
        d = distributions(p, 40)
        col = PALETTE[k % len(PALETTE)]
        for c, key in enumerate(["chord", "twist", "thickness"], start=1):
            fig.add_trace(go.Scatter(x=d["r"], y=d[key], name=p.name, line=dict(color=col),
                                     showlegend=(c == 1)), row=1, col=c)
    fig.update_xaxes(title_text="radius (m)")
    fig.update_layout(height=380, margin=dict(l=0, r=0, t=40, b=0))
    return fig
