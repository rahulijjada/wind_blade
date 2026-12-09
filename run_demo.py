"""
Headless end-to-end demo (no browser): presets -> evaluate -> Genetic Algorithm ->
baseline vs optimised -> files in results/.   Run:  python run_demo.py
"""
from pathlib import Path
from config import OperatingConditions, Constraints
from design.blade_generator import preset_designs
from design.export import save_stl, section_table
from optimization.genetic_algorithm import run_ga, GAConfig
from visualization.comparison import summary_table

ops, cons = OperatingConditions(), Constraints()
out = Path("results"); out.mkdir(exist_ok=True)
base = preset_designs(ops.rotor_radius, ops.hub_radius)[0]

print(f"Conditions: V={ops.wind_speed} m/s, R={ops.rotor_radius} m, lambda={ops.tip_speed_ratio:.2f}")
ga = run_ga(ops, cons, GAConfig(population=40, generations=30, seed=42), seed_designs=[base])
df, ev = summary_table(preset_designs(ops.rotor_radius, ops.hub_radius) + [ga.best_params], ops, cons)
print(df.to_string(index=False))
b, o = ev[base.name], ev[ga.best_params.name]
print(f"\nBaseline Cp {b['cp']:.4f} -> Optimised Cp {o['cp']:.4f}  "
      f"({o['aero']['power_kw'] - b['aero']['power_kw']:+.1f} kW)  [simplified BEM estimate, NOT CFD]")
df.to_csv(out / "results_summary.csv", index=False)
ga.history.to_csv(out / "ga_history.csv", index=False)
section_table(ga.best_params).to_csv(out / "optimized_sections.csv", index=False)
save_stl(ga.best_params, out / "optimized_blade.stl")
print("Saved files in results/")
