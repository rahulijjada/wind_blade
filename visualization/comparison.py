"""Charts and tables that compare designs (always under identical conditions)."""
import numpy as np
import pandas as pd
from config import BETZ_LIMIT
from optimization.fitness_function import evaluate_design
from aerodynamics.performance_calculator import cp_curve
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]


def summary_table(designs, ops, cons):
    """One row per design. Returns (DataFrame, dict name -> full evaluation)."""
    rows, evals = [], {}
    for p in designs:
        e = evaluate_design(p, ops, cons)
        evals[p.name] = e
        a, s = e["aero"], e["structure"]
        rows.append({
            "Design": p.name, "Cp": round(a["cp"], 4),
            "Power (kW)": round(a["power_kw"], 1), "Torque (kN m)": round(a["torque_knm"], 1),
            "Thrust (kN)": round(a["thrust_kn"], 1), "Mean L/D (outer)": round(a["mean_ld"], 1),
            "% of Betz limit": round(100 * a["betz_fraction"], 1),
            "Max AoA outer (deg)": round(a["max_alpha_outer"], 1),
            "Max stress (MPa)": round(s["max_stress_mpa"], 1),
            "Mass (kg)": round(s["mass_kg"]), "Feasible": e["feasible"],
            "Fitness": round(e["fitness"], 4), "Converged": a["converged"],
        })
    return pd.DataFrame(rows), evals


def performance_bars(df):
    import plotly.graph_objects as go
    fig = go.Figure(go.Bar(x=df["Design"], y=df["Cp"], marker_color=PALETTE[:len(df)],
                           text=df["Cp"], textposition="outside"))
    fig.add_hline(y=BETZ_LIMIT, line_dash="dash", annotation_text="Betz limit 0.593")
    fig.update_layout(title="Power coefficient Cp (estimated, simplified BEM)",
                      yaxis=dict(range=[0, 0.65], title="Cp"), height=380,
                      margin=dict(l=0, r=0, t=40, b=0))
    return fig


def cp_lambda_figure(designs, ops, tsr=None):
    import plotly.graph_objects as go
    tsr = np.linspace(4, 11, 15) if tsr is None else tsr
    fig = go.Figure()
    for k, p in enumerate(designs):
        c = cp_curve(p, ops, tsr)
        fig.add_trace(go.Scatter(x=c[:, 0], y=c[:, 1], mode="lines+markers", name=p.name,
                                 line=dict(color=PALETTE[k % len(PALETTE)])))
    fig.add_hline(y=BETZ_LIMIT, line_dash="dash", annotation_text="Betz limit")
    fig.update_layout(title="Cp vs tip-speed ratio", xaxis_title="Tip-speed ratio",
                      yaxis_title="Cp", height=380, margin=dict(l=0, r=0, t=40, b=0))
    return fig


def spanwise_figure(evals, key, title, ylabel):
    """Plot a per-slice BEM quantity (alpha_deg, cl, cd, a, lift_per_m...) along the span."""
    import plotly.graph_objects as go
    fig = go.Figure()
    for k, (name, e) in enumerate(evals.items()):
        fig.add_trace(go.Scatter(x=e["aero"]["geometry"]["r"], y=e["aero"]["bem"][key],
                                 name=name, line=dict(color=PALETTE[k % len(PALETTE)])))
    fig.update_layout(title=title, xaxis_title="radius (m)", yaxis_title=ylabel, height=340,
                      margin=dict(l=0, r=0, t=40, b=0))
    return fig


def ga_progress_figure(history):
    import plotly.graph_objects as go
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=history["generation"], y=history["best_fitness"], name="Best fitness"))
    fig.add_trace(go.Scatter(x=history["generation"], y=history["mean_fitness"], name="Population mean"))
    fig.update_layout(title="Genetic Algorithm progress", xaxis_title="Generation",
                      yaxis_title="Fitness (Cp - penalties)", height=380,
                      margin=dict(l=0, r=0, t=40, b=0))
    return fig
