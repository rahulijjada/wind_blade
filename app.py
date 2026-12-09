"""
Streamlit dashboard - AI-based generative design & aerodynamic optimisation of wind turbine blades.
Run with:   streamlit run app.py
"""
import json
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

from config import OperatingConditions, Constraints, MATERIALS, BETZ_LIMIT
from design.blade_generator import preset_designs, random_designs
from design.blade_geometry import BladeParams
from design.export import stl_ascii, section_table
from optimization.genetic_algorithm import GAConfig, run_ga
from simulation import cfd_simulation as cfd
from visualization import blade_3d, comparison

st.set_page_config(page_title="Wind Turbine Blade Designer", layout="wide")


# ---- small helpers (work across Streamlit versions)
def show_chart(fig):
    try:
        st.plotly_chart(fig, width="stretch")
    except TypeError:
        st.plotly_chart(fig, use_container_width=True)


def show_table(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True)


ss = st.session_state
ss.setdefault("designs", [])
ss.setdefault("ga", None)
ss.setdefault("baseline_name", None)

# ================================================================= sidebar
st.sidebar.title("Inputs")
st.sidebar.subheader("Operating conditions")
wind = st.sidebar.number_input("Wind speed (m/s)", 3.0, 25.0, 10.0, 0.5)
rho = st.sidebar.number_input("Air density (kg/m³)", 0.8, 1.4, 1.225, 0.005, format="%.3f")
R = st.sidebar.number_input("Rotor radius (m)", 5.0, 120.0, 40.0, 1.0)
hub = st.sidebar.number_input("Hub radius (m)", 0.5, 0.15 * R, min(2.0, 0.1 * R), 0.5)
nb = st.sidebar.selectbox("Number of blades", [2, 3, 4], index=1)
default_rpm = round(7.0 * wind / R * 60 / (2 * 3.14159265), 1)
rpm = st.sidebar.number_input("Rotational speed (rpm)", 1.0, 60.0, float(max(1.0, min(default_rpm, 60.0))), 0.1,
                              help="Default gives tip-speed ratio ≈ 7.")
ops = OperatingConditions(wind, rho, rpm, nb, R, hub)
st.sidebar.caption(f"Blade length = rotor radius − hub radius = **{ops.blade_length:.1f} m**  \n"
                   f"Tip-speed ratio λ = **{ops.tip_speed_ratio:.2f}**  \n"
                   f"Tip speed = **{ops.tip_speed:.0f} m/s**")

st.sidebar.subheader("Material & constraints")
material = st.sidebar.selectbox("Blade material", list(MATERIALS))
cons = Constraints(
    max_chord=st.sidebar.number_input("Max chord (m)", 0.5, 20.0, round(0.11 * R, 1), 0.1),
    min_tip_chord=st.sidebar.number_input("Min tip chord (m)", 0.05, 5.0, round(0.0075 * R, 2), 0.05),
    min_root_thickness=st.sidebar.slider("Min root thickness (t/c)", 0.15, 0.45, 0.25, 0.01),
    max_tip_speed=st.sidebar.number_input("Max tip speed (m/s)", 40.0, 120.0, 90.0, 1.0),
    max_mass=st.sidebar.number_input("Max blade mass (kg)", 100.0, 5.0e6, float(round(0.19 * R ** 3, -2)), 100.0),
    max_alpha_deg=st.sidebar.slider("Max angle of attack, outer blade (deg)", 6.0, 14.0, 11.0, 0.5),
    safety_factor=st.sidebar.number_input("Safety factor", 1.0, 10.0, 3.0, 0.5),
    material=material)

st.sidebar.subheader("Genetic Algorithm")
pop = st.sidebar.slider("Population", 10, 120, 40, 5)
gens = st.sidebar.slider("Generations", 5, 100, 30, 5)
seed = st.sidebar.number_input("Random seed", 0, 99999, 42, 1)

# ================================================================== header
st.title("🌬️ AI-Based Generative Design & Aerodynamic Optimisation of Wind Turbine Blades")
st.warning("All aerodynamic numbers below are **estimates from a simplified Blade-Element-Momentum model** "
           "with analytic airfoil data. They are **not CFD** and **not validated** against measurements. "
           "Use them to compare designs, not as absolute predictions.")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Power in the wind", f"{ops.wind_power / 1e3:,.0f} kW")
m2.metric("Betz limit (max possible)", f"{BETZ_LIMIT * ops.wind_power / 1e3:,.0f} kW")
m3.metric("Tip-speed ratio", f"{ops.tip_speed_ratio:.2f}")
m4.metric("Swept area", f"{ops.swept_area:,.0f} m²")

tabs = st.tabs(["1 · Generate & view", "2 · Performance", "3 · Optimise (GA)",
                "4 · Compare", "5 · CFD (OpenFOAM)", "6 · Export", "ℹ️ Assumptions"])

designs = ss["designs"]
stale = [d.name for d in designs if abs(d.rotor_radius - R) > 1e-9 or abs(d.hub_radius - hub) > 1e-9]
table_df, evals = (comparison.summary_table(designs, ops, cons) if designs else (None, {}))

# ============================================================ 1 generate
with tabs[0]:
    c1, c2 = st.columns([1, 2])
    with c1:
        n_rand = st.slider("Extra random designs", 0, 6, 2)
        if st.button("⚙️ Generate blade designs", type="primary"):
            ds = preset_designs(R, hub) + random_designs(n_rand, R, hub, seed=int(seed))
            ss["designs"], ss["ga"], ss["baseline_name"] = ds, None, ds[0].name
            st.rerun()
        st.caption("Creates 3 hand-made designs (baseline, wide-chord, slim high-twist) "
                   "plus random ones from the generative rules.")
        if stale:
            st.error("Rotor/hub size changed since these designs were made. Click Generate again.")
    if designs:
        with c2:
            layout = st.radio("3D layout", ["side_by_side", "overlay"], horizontal=True)
        names = st.multiselect("Designs to show", [d.name for d in designs],
                               default=[d.name for d in designs[:3]])
        sel = [d for d in designs if d.name in names]
        if sel:
            show_chart(blade_3d.blade_figure(sel, layout))
            show_chart(blade_3d.distribution_figure(sel))
            one = st.selectbox("Airfoil sections of", [d.name for d in sel])
            show_chart(blade_3d.section_figure(next(d for d in sel if d.name == one)))
    else:
        st.info("Click **Generate blade designs** to start.")

# ========================================================== 2 performance
with tabs[1]:
    if not designs:
        st.info("Generate designs first.")
    else:
        show_table(table_df)
        st.caption("Feasible = satisfies every constraint in the sidebar. Infeasible designs are "
                   "penalised by the optimiser.")
        a, b = st.columns(2)
        with a:
            show_chart(comparison.performance_bars(table_df))
        with b:
            show_chart(comparison.cp_lambda_figure(designs[:6], ops))
        which = st.selectbox("Spanwise quantity", ["alpha_deg", "cl", "cd", "a", "lift_per_m", "drag_per_m"])
        pretty = {"alpha_deg": "Angle of attack (deg)", "cl": "Lift coefficient", "cd": "Drag coefficient",
                  "a": "Axial induction factor", "lift_per_m": "Lift (N/m)", "drag_per_m": "Drag (N/m)"}
        show_chart(comparison.spanwise_figure(dict(list(evals.items())[:6]), which, pretty[which], pretty[which]))
        bad = [n for n, e in evals.items() if not e["aero"]["converged"]]
        if bad:
            st.warning(f"BEM did not fully converge for: {', '.join(bad)}")

# ============================================================== 3 optimise
with tabs[2]:
    st.markdown("**Objective:** maximise Cp (power coefficient) minus penalties for broken constraints, "
                "under the operating conditions in the sidebar.")
    if not designs:
        st.info("Generate designs first (the first design is used as the baseline).")
    elif st.button("🧬 Run Genetic Algorithm", type="primary"):
        bar = st.progress(0.0, text="Evolving…")
        cb = lambda g, n, f: bar.progress(g / n, text=f"Generation {g}/{n} · best fitness {f:.4f}")
        base = next(d for d in designs if d.name == ss["baseline_name"])
        cfg = GAConfig(population=pop, generations=gens, seed=int(seed))
        ss["ga"] = run_ga(ops, cons, cfg, seed_designs=[base], progress=cb)
        bar.empty()
    ga = ss["ga"]
    if ga is not None:
        show_chart(comparison.ga_progress_figure(ga.history))
        ev = ga.best_eval
        st.success(f"Best design: Cp = {ev['cp']:.4f} · feasible = {ev['feasible']} · "
                   f"{ga.config.generations} generations · population {ga.config.population} · seed {ga.config.seed}")
        if not ev["feasible"]:
            st.error("No fully feasible design was found - relax constraints or run longer.")
        st.dataframe(pd.DataFrame([ga.best_params.to_dict()]))

# =============================================================== 4 compare
with tabs[3]:
    ga = ss["ga"]
    if not designs or ga is None:
        st.info("Run the optimiser to compare the baseline with the optimised design.")
    else:
        base = next(d for d in designs if d.name == ss["baseline_name"])
        opt = ga.best_params
        df, ev2 = comparison.summary_table([base, opt], ops, cons)
        show_table(df)
        cb_, co_ = ev2[base.name], ev2[opt.name]
        d_cp = co_["cp"] - cb_["cp"]
        d_pw = co_["aero"]["power_kw"] - cb_["aero"]["power_kw"]
        if co_["feasible"] and d_cp > 1e-4:
            st.success(f"Under identical conditions the optimised blade gives **{d_pw:+.1f} kW** "
                       f"({100 * d_pw / cb_['aero']['power_kw']:+.1f} %) and Cp {d_cp:+.4f} versus the baseline "
                       "- in this simplified model.")
        else:
            st.warning("The optimised design is NOT demonstrably better than the baseline under these "
                       "conditions/constraints. No improvement is claimed.")
        show_chart(blade_3d.blade_figure([base, opt], "overlay"))
        show_chart(blade_3d.distribution_figure([base, opt]))
        show_chart(comparison.cp_lambda_figure([base, opt], ops))

# ================================================================== 5 CFD
with tabs[4]:
    st.markdown("This tab prepares an **OpenFOAM** case (non-rotating blade in a steady uniform stream, "
                "k-ω SST). CFD numbers appear **only** if OpenFOAM actually produced them.")
    st.write("OpenFOAM detected:", "✅ yes" if cfd.is_openfoam_available() else "❌ no (Linux/WSL2 install needed)")
    if designs:
        pick = st.selectbox("Design for CFD", [d.name for d in designs] + (["AI-optimized"] if ss["ga"] else []))
        params = ss["ga"].best_params if pick == "AI-optimized" else next(d for d in designs if d.name == pick)
        case_dir = Path("results") / "cfd" / pick.replace(" ", "_")
        if st.button("📁 Write OpenFOAM case"):
            cfd.prepare_case(params, ops, case_dir)
            st.success(f"Case written to {case_dir.resolve()} - run ./Allrun there.")
        if cfd.is_openfoam_available() and st.button("▶️ Run OpenFOAM (can take long)"):
            with st.spinner("Running…"):
                st.write(cfd.run_case(case_dir))
        res = cfd.read_results(case_dir)
        if res["status"] == "ok":
            st.success("Results read from OpenFOAM output:")
            st.json(res)
        else:
            st.info(f"CFD status: {res['status']}. {res['message']}")
    else:
        st.info("Generate designs first.")

# ================================================================ 6 export
with tabs[5]:
    pool = list(designs) + ([ss["ga"].best_params] if ss["ga"] else [])
    if not pool:
        st.info("Nothing to export yet.")
    else:
        name = st.selectbox("Blade to export", [d.name for d in pool])
        p = next(d for d in pool if d.name == name)
        st.download_button("⬇️ STL (open in FreeCAD, Blender, slicer)", stl_ascii(p),
                           file_name=f"{name.replace(' ', '_')}.stl", mime="model/stl")
        st.download_button("⬇️ Section table (CSV)", section_table(p).to_csv(index=False),
                           file_name=f"{name.replace(' ', '_')}_sections.csv", mime="text/csv")
        st.download_button("⬇️ Parameters + conditions (JSON)",
                           json.dumps({"blade": p.to_dict(), "operating_conditions": ops.to_dict(),
                                       "constraints": cons.to_dict()}, indent=2),
                           file_name=f"{name.replace(' ', '_')}.json", mime="application/json")
        if table_df is not None:
            st.download_button("⬇️ All results (CSV)", table_df.to_csv(index=False),
                               file_name="results_summary.csv", mime="text/csv")
        if ss["ga"] is not None:
            st.download_button("⬇️ GA history (CSV)", ss["ga"].history.to_csv(index=False),
                               file_name="ga_history.csv", mime="text/csv")

# ============================================================ assumptions
with tabs[6]:
    st.markdown("""
**What the numbers are:** estimates from Blade Element Momentum (BEM) theory with Prandtl tip/hub loss and the
Buhl high-induction correction.

**Main limitations**
- Lift/drag come from simple analytic formulas, not wind-tunnel data or XFOIL; Reynolds number is ignored.
- No 3D flow, dynamic stall, yaw, turbulence, wind shear, tower or blade flexibility.
- Structural check is a crude thin-shell bending estimate - real blades need spars and FEA.
- Cp is always checked against the Betz limit (0.593); anything above is rejected as non-physical.
- Optimised designs can sit on parameter bounds because the simple model rewards thin, lightly cambered tips.

**Honesty rule:** a design is called "better" only if the simulation shows it, under identical conditions, with all constraints met.
""")
