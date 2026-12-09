"""
Turn BEM output into engineering numbers: power, Cp, torque, efficiency,
plus a crude structural / mass screening.  All values are SIMPLIFIED ESTIMATES.
"""
import numpy as np
from config import OperatingConditions, Constraints, MATERIALS, BETZ_LIMIT
from design.blade_geometry import BladeParams, distributions
from aerodynamics.aerodynamic_model import solve_bem

LABEL = "Estimated (simplified BEM model) - NOT CFD"


def evaluate_aero(params: BladeParams, ops: OperatingConditions, n_elements=30,
                  omega=None):
    """Run BEM for one blade design. `omega` overrides the rotor speed (for sweeps)."""
    d = distributions(params, n_elements)
    om = ops.omega if omega is None else omega
    res = solve_bem(d["r"], d["dr"], d["chord"], d["twist"], d["thickness"],
                    params.camber, ops.wind_speed, om, ops.n_blades,
                    ops.air_density, params.rotor_radius, params.hub_radius)
    p_wind = ops.wind_power
    cp = res["power"] / p_wind
    ld = np.divide(res["cl"], res["cd"], out=np.zeros_like(res["cl"]), where=res["cd"] > 0)
    # power-weighted average L/D over the outer half (where the power is made)
    outer = d["x"] > 0.3
    out = dict(
        label=LABEL,
        cp=float(cp), power_kw=float(res["power"] / 1e3), torque_knm=float(res["torque"] / 1e3),
        thrust_kn=float(res["thrust"] / 1e3), wind_power_kw=float(p_wind / 1e3),
        tip_speed_ratio=om * ops.rotor_radius / ops.wind_speed,
        betz_fraction=float(cp / BETZ_LIMIT),
        betz_violation=bool(cp > BETZ_LIMIT),
        mean_ld=float(np.mean(ld[outer])),
        max_alpha_outer=float(np.max(res["alpha_deg"][outer])),
        converged=res["converged"], iterations=res["iterations"],
        geometry=d, bem=res,
    )
    return out


def structural_estimate(params: BladeParams, aero, ops: OperatingConditions,
                        cons: Constraints, shell_fraction=0.03):
    """
    CRUDE screening of bending stress and blade mass.

    Model: blade skin is a thin shell whose wall thickness = 3 % of local airfoil
    thickness; the load-carrying box is ~50 % of the chord wide. Flapwise bending
    moment comes from the BEM thrust loads. Real blades use spar caps, shear webs
    and detailed FEA - this only catches obviously bad designs.
    """
    d, bem = aero["geometry"], aero["bem"]
    r, dr, c = d["r"], d["dr"], d["chord"]
    h = d["thickness"] * c                       # airfoil depth (m)
    w = shell_fraction * h                       # wall thickness (m)
    b = 0.5 * c                                  # box width (m)
    I = np.maximum(b * w * h ** 2 / 2.0, 1e-12)  # second moment of area (m^4)

    load = bem["dFn"] * dr                       # N on each slice (one blade)
    # bending moment at each slice = sum of (outboard load x lever arm)
    M = np.array([np.sum(load[i:] * (r[i:] - r[i])) for i in range(len(r))])
    stress = M * (h / 2.0) / I / 1e6             # MPa
    mat = MATERIALS[cons.material]
    allowable = mat["strength_mpa"] / cons.safety_factor
    perimeter = 2.05 * c
    mass = float(np.sum(mat["density"] * perimeter * w * dr))
    return dict(stress_mpa=stress, max_stress_mpa=float(stress.max()),
                allowable_mpa=allowable, mass_kg=mass, moment_nm=M)


def cp_curve(params: BladeParams, ops: OperatingConditions, tsr_values):
    """Cp versus tip-speed ratio at the user's wind speed (varies rotor speed)."""
    out = []
    for lam in tsr_values:
        om = lam * ops.wind_speed / ops.rotor_radius
        a = evaluate_aero(params, ops, omega=om)
        out.append((lam, a["cp"]))
    return np.array(out)
