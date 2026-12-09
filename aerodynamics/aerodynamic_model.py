"""
Simplified aerodynamic model: airfoil polar + Blade Element Momentum (BEM) solver.

*** THIS IS AN ENGINEERING ESTIMATE, NOT A VALIDATED SIMULATION. ***
Main simplifications (be ready to explain these in your viva):
  1. Lift/drag come from simple formulas (thin-airfoil theory + a smooth stall
     blend + flat-plate behaviour after stall), NOT from wind-tunnel data or XFOIL.
  2. Reynolds number effects, surface roughness, and dynamic stall are ignored.
  3. BEM treats every blade slice independently (no spanwise flow, no 3D effects
     except the Prandtl tip/hub loss correction).
  4. Steady, uniform wind, no wind shear, no yaw, rigid blade, no tower.
Use it to RANK designs against each other. Do not trust absolute numbers to
better than roughly +-10-15 %. Use CFD / measured polars for anything more.
"""
import numpy as np


# ------------------------------------------------------------------ polar
def polar(alpha_deg, camber, thickness):
    """
    Cl and Cd of a NACA-4-digit-like airfoil (simplified).

    alpha_deg : angle of attack (deg)      camber : NACA M (fraction)
    thickness : t/c (fraction)
    """
    alpha = np.radians(alpha_deg)
    alpha0_deg = -100.0 * camber                 # ~ -1 deg per 1 % camber
    alpha_e = np.radians(alpha_deg - alpha0_deg)  # angle from zero-lift line
    slope = 2.0 * np.pi * 0.85                   # thin-airfoil 2*pi, reduced for viscosity

    cl_lin = slope * alpha_e
    cd0 = 0.006 + 0.05 * thickness ** 2          # thicker = more drag
    cd_lin = cd0 + 0.008 * cl_lin ** 2

    # flat plate (deep stall)
    cl_fp = np.sin(2.0 * alpha)
    cd_fp = cd0 + 1.98 * np.sin(alpha) ** 2

    # smooth switch from attached flow to stalled flow near 14 deg
    arg = np.clip((np.abs(np.degrees(alpha_e)) - 14.0) / 1.5, -50, 50)
    w = 1.0 / (1.0 + np.exp(arg))                # 1 = attached, 0 = stalled
    return w * cl_lin + (1 - w) * cl_fp, w * cd_lin + (1 - w) * cd_fp


# -------------------------------------------------------------------- BEM
def solve_bem(r, dr, chord, twist_deg, thickness, camber,
              V, omega, B, rho, R, hub, max_iter=300, tol=1e-6):
    """
    Blade Element Momentum solver (vectorised over all blade slices).

    Idea: the wind slows down (axial induction a) and the wake swirls
    (tangential induction a'). We guess a, a', compute the flow angle phi,
    look up Cl/Cd, then update a, a' from momentum theory. Repeat until stable.

    Includes Prandtl tip and hub loss factors and the Buhl high-induction
    correction (replaces the invalid momentum equation when a > 0.4).
    Returns a dict of per-slice arrays and totals.
    """
    theta = np.radians(twist_deg)
    sigma = B * chord / (2.0 * np.pi * r)        # local solidity
    a = np.full_like(r, 0.2)
    ap = np.zeros_like(r)
    converged = False

    for it in range(max_iter):
        phi = np.arctan2((1.0 - a) * V, (1.0 + ap) * omega * r)
        sphi = np.where(np.abs(np.sin(phi)) < 1e-6, 1e-6, np.sin(phi))
        cphi = np.cos(phi)
        alpha_deg = np.degrees(phi - theta)
        cl, cd = polar(alpha_deg, camber, thickness)
        cn = cl * cphi + cd * sphi               # force normal to rotor plane
        ct = cl * sphi - cd * cphi               # force along rotation (makes torque)

        # Prandtl tip and hub loss
        f_tip = B / 2.0 * (R - r) / (r * np.abs(sphi))
        f_hub = B / 2.0 * (r - hub) / (hub * np.abs(sphi))
        F = (2 / np.pi * np.arccos(np.clip(np.exp(-f_tip), 0, 1))) * \
            (2 / np.pi * np.arccos(np.clip(np.exp(-f_hub), 0, 1)))
        F = np.maximum(F, 0.01)

        # axial induction (with Buhl correction)
        ct_thrust = (1.0 - a) ** 2 * sigma * cn / sphi ** 2
        a_mom = 1.0 / (4.0 * F * sphi ** 2 / (sigma * cn + 1e-12) + 1.0)
        disc = np.maximum(ct_thrust * (50.0 - 36.0 * F) + 12.0 * F * (3.0 * F - 4.0), 0.0)
        a_buhl = (18.0 * F - 20.0 - 3.0 * np.sqrt(disc)) / (36.0 * F - 50.0)
        a_new = np.where(ct_thrust > 0.96, a_buhl, a_mom)
        a_new = np.clip(a_new, 0.0, 0.95)

        # tangential induction
        x = np.clip(sigma * ct / (4.0 * F * sphi * cphi + 1e-12), -0.5, 0.9)
        ap_new = np.clip(x / (1.0 - x), -0.5, 1.0)

        err = max(np.max(np.abs(a_new - a)), np.max(np.abs(ap_new - ap)))
        a = 0.6 * a + 0.4 * a_new                # relaxation keeps the loop stable
        ap = 0.6 * ap + 0.4 * ap_new
        if err < tol:
            converged = True
            break

    # final forces with converged values
    phi = np.arctan2((1.0 - a) * V, (1.0 + ap) * omega * r)
    sphi, cphi = np.sin(phi), np.cos(phi)
    alpha_deg = np.degrees(phi - theta)
    cl, cd = polar(alpha_deg, camber, thickness)
    cn = cl * cphi + cd * sphi
    ct = cl * sphi - cd * cphi
    W2 = ((1.0 - a) * V) ** 2 + ((1.0 + ap) * omega * r) ** 2   # relative speed^2
    q = 0.5 * rho * W2 * chord
    dFn = q * cn                       # N/m per blade, thrust direction
    dFt = q * ct                       # N/m per blade, torque direction
    lift = q * cl                      # N/m   (perpendicular to relative wind)
    drag = q * cd                      # N/m   (along relative wind)

    thrust = B * np.sum(dFn * dr)
    torque = B * np.sum(dFt * r * dr)
    power = torque * omega
    return dict(a=a, ap=ap, phi_deg=np.degrees(phi), alpha_deg=alpha_deg, cl=cl, cd=cd,
                lift_per_m=lift, drag_per_m=drag, dFn=dFn, dFt=dFt, W=np.sqrt(W2),
                thrust=thrust, torque=torque, power=power,
                converged=converged, iterations=it + 1)
