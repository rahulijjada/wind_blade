# AI-Based Generative Design & Aerodynamic Optimisation of Wind Turbine Blades

A Python application that **generates** wind-turbine blade geometries, **estimates** their aerodynamic
performance with Blade Element Momentum (BEM) theory, **optimises** them with a Genetic Algorithm,
shows them in **interactive 3D**, exports **STL**, and prepares an **OpenFOAM** CFD case.

> ⚠️ **Honesty note.** All power/Cp/torque numbers are *estimates from a simplified model* with analytic
> airfoil data. They are **not CFD** and **not validated**. The CFD module only reports numbers that
> OpenFOAM itself wrote to disk; otherwise it says "not run".

---------------------------------------------------------------------------

## 1. Install (Windows / macOS / Linux)

1. Install **Python 3.10 or newer** from python.org (tick "Add Python to PATH" on Windows).
2. Install **VS Code** (code.visualstudio.com) + its "Python" extension.
3. Open a terminal **in the project folder** and run:

```bash
python -m venv .venv
# Windows:   .venv\Scripts\activate
# Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Optional: **FreeCAD** (freecad.org) to inspect STL files; **OpenFOAM** (Linux, or Windows via WSL2) for CFD.

## 2. Run

```bash
python milestone1_three_blades.py   # first milestone: 3 blades -> results/three_blades.html + STL
python run_demo.py                  # full pipeline without a browser; prints a results table
pytest -q                           # 10 automated tests
streamlit run app.py                # the dashboard (opens http://localhost:8501)
```

Dashboard workflow: set inputs in the sidebar → **Generate blade designs** → look at 3D and performance →
**Run Genetic Algorithm** → **Compare** baseline vs optimised → **Export** STL/CSV/JSON.

## 3. How it works (simple version)

| Idea | In this project |
|---|---|
| Blade = stack of airfoil slices | `design/blade_geometry.py` builds NACA 4-digit sections, scales them by the chord, twists them, and joins them into a closed 3D mesh |
| Why chord & twist vary | Tip moves faster than root, so wind hits each slice at a different angle. Twist keeps every slice at a good angle of attack; chord is wide at the root (strength, slow speed) and slim at the tip |
| Performance | `aerodynamics/aerodynamic_model.py`: BEM cuts the blade into 30 slices, finds how the wind slows (induction), gets lift/drag per slice, adds up torque → power → Cp |
| Betz limit | Cp is checked against 16/27 = 0.593; above that a design is rejected as non-physical |
| Optimisation | `optimization/genetic_algorithm.py`: 12 numbers describe a blade. Selection → crossover → mutation → elitism, repeated each generation, fixed random seed |
| Objective | `fitness = Cp − penalties` (chord, tip chord, root thickness, tip speed, stress, mass, stall margin) |
| Fair comparison | Every design is evaluated at the same wind speed, density, rpm, radius, and constraints |

## 4. Folder structure

```
app.py                      Streamlit dashboard
config.py                   operating conditions, materials, constraints, Betz limit
design/                     blade_geometry (airfoil+mesh), blade_generator (presets/random/bounds), export (STL/CSV)
aerodynamics/               aerodynamic_model (polar + BEM), performance_calculator (Cp, power, stress, mass)
optimization/               fitness_function, genetic_algorithm
simulation/cfd_simulation   OpenFOAM case writer / runner / result reader
visualization/              blade_3d (Plotly 3D), comparison (charts, tables)
tests/                      automated tests
results/                    outputs
```

The 12 genes: root chord, max chord, max-chord position, tip chord, root twist, tip twist, twist exponent,
camber, camber position, root thickness, tip thickness, blade pitch.

## 5. Example result (seed 42, V=10 m/s, R=40 m, λ=7, glass fibre)

| Design | Cp | Power (kW) | Feasible |
|---|---|---|---|
| Baseline | 0.419 | 1290 | yes |
| Wide chord | 0.434 | 1337 | yes |
| Slim high-twist | 0.340 | 1046 | **no** (stress limit) |
| GA-optimised | 0.456 | 1403 | yes |

*Simplified-model estimates, not CFD.* The GA improvement (+0.037 Cp, about +9 %) exists inside this model.
The optimiser pushes the tip thickness to its lower bound because the simple drag formula rewards thin
airfoils; a validated polar would be needed to confirm that.

## 6. OpenFOAM (CFD)

`simulation/cfd_simulation.py` writes a complete case: blade STL, blockMesh, snappyHexMesh, k-ω SST,
`simpleFoam`, force output, and an `Allrun` script. In the dashboard: **CFD tab → Write OpenFOAM case**, then
in a terminal with OpenFOAM loaded: `cd results/cfd/<design> && ./Allrun`, open `case.foam` in ParaView
to see pressure and velocity fields. After it finishes, the dashboard reads the force file.

Limits you must state in your report:
- Level 1 = **non-rotating** blade in a uniform stream (inflow = relative wind at 75 % radius), so it
  is **not** a rotor-power simulation and not directly comparable with BEM.
- Case syntax targets OpenFOAM.com (ESI) v2306+ and was **not executed** while writing this project
  (OpenFOAM was unavailable). Expect small syntax fixes; always run `checkMesh`.
- Level 2 (future work): rotating mesh (MRF/AMI), boundary layers (`addLayers`), mesh-independence study,
  comparison with BEM torque.

## 7. FreeCAD

Download an STL from the dashboard → FreeCAD → *File → Import* → select the STL → switch to the **Part**
workbench → *Part → Create shape from mesh* → *Convert to solid* to measure or export STEP.

## 8. What was tested and what was not

- ✅ Automated tests (geometry watertight, Betz limit on 600+ designs, power ∝ V³ at constant λ, BEM
  convergence, GA reproducibility, STL format, CFD case files, no fake CFD results).
- ✅ Headless pipeline (`run_demo.py`) executed.
- ⚠️ The Streamlit UI and Plotly figures could not be launched in the build sandbox (no network /
  packages). They were syntax-checked only. If you hit an error on first run, send me the message.
- ❌ OpenFOAM was not run. ❌ No validation against measured turbine data.

## 9. Limitations (read before presenting)

1. Analytic lift/drag (no wind-tunnel/XFOIL data, no Reynolds effects, simplified stall).
2. BEM ignores 3D flow, dynamic stall, yaw, turbulence, shear, tower, blade flexibility.
3. Structure is a thin-shell bending screen, not FEA; mass is approximate.
4. Material strengths are order-of-magnitude placeholders.
5. NACA 4-digit airfoils are for learning; real blades use DU/FFA-W families.

## 10. Ideas to extend (good for the final report)

- Replace `polar()` with XFOIL / tabulated polars; add Reynolds dependence.
- Multi-objective optimisation (Cp vs mass) with NSGA-II (DEAP or pymoo).
- Annual energy production with a Weibull wind distribution.
- Level-2 CFD with MRF and comparison against BEM.

## 11. Suggested report outline

1. Introduction & objectives 2. Blade aerodynamics theory 3. Geometry parameterisation 4. BEM model & assumptions
5. Genetic Algorithm 6. Software architecture 7. Results (tables/graphs above) 8. CFD setup & status
9. Limitations 10. Conclusion & future work.

## 12. Likely viva questions

- Why is the tip twisted less than the root? (flow angle φ = arctan(V/Ωr) is smaller at the tip)
- What is the Betz limit and where is it checked? (`BETZ_LIMIT`, `fitness_function.py`)
- Is the optimised blade really better? (only in the simplified model, under identical conditions and constraints)
- Why a GA and not gradient descent? (non-smooth objective with penalties and stall; many parameters)
