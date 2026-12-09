"""
Objective function for the optimiser.

fitness = Cp  -  penalty                     (bigger is better)

Cp is the power coefficient from the simplified BEM model. The penalty grows
when a design breaks a constraint, so the Genetic Algorithm learns to avoid
those designs. Every design is judged under IDENTICAL operating conditions.
"""
import numpy as np
from config import OperatingConditions, Constraints
from design.blade_geometry import BladeParams
from aerodynamics.performance_calculator import evaluate_aero, structural_estimate

PENALTY_WEIGHT = 2.0      # 10 % violation costs 0.2 Cp


def evaluate_design(params: BladeParams, ops: OperatingConditions, cons: Constraints,
                    n_elements=30):
    aero = evaluate_aero(params, ops, n_elements)
    st = structural_estimate(params, aero, ops, cons)
    over = lambda value, limit: max(0.0, (value - limit) / limit)
    under = lambda value, limit: max(0.0, (limit - value) / limit)

    viol = {
        "max_chord": over(params.chord_max, cons.max_chord),
        "tip_chord": under(params.chord_tip, cons.min_tip_chord),
        "root_thickness": under(params.thick_root, cons.min_root_thickness),
        "tip_speed": over(ops.tip_speed, cons.max_tip_speed),
        "stress": over(st["max_stress_mpa"], st["allowable_mpa"]),
        "mass": over(st["mass_kg"], cons.max_mass),
        "stall_margin": over(aero["max_alpha_outer"], cons.max_alpha_deg),
    }
    penalty = PENALTY_WEIGHT * sum(viol.values())
    if not aero["converged"]:
        penalty += 0.5
    if aero["betz_violation"]:
        penalty += 5.0                       # physically impossible -> reject
    fitness = aero["cp"] - penalty
    return dict(fitness=float(fitness), cp=aero["cp"], penalty=float(penalty),
                feasible=bool(penalty == 0.0), violations=viol,
                aero=aero, structure=st)
