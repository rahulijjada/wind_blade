"""
Generative design: create many different blades from a few rules.

Three ways to generate designs:
  1. preset_designs()  - three hand-made, engineering-sensible starting blades
  2. random_design()   - one random blade inside sensible bounds
  3. the Genetic Algorithm (optimization/genetic_algorithm.py) which evolves them
"""
import numpy as np
from design.blade_geometry import BladeParams, GENE_NAMES


def gene_bounds(R):
    """Allowed (low, high) for every gene. Chords scale with rotor radius R."""
    return {
        "chord_root":    (0.04 * R, 0.09 * R),
        "chord_max":     (0.06 * R, 0.12 * R),
        "chord_max_pos": (0.08, 0.40),
        "chord_tip":     (0.008 * R, 0.030 * R),
        "twist_root":    (12.0, 40.0),
        "twist_tip":     (-2.0, 6.0),
        "twist_exp":     (1.0, 4.0),
        "camber":        (0.0, 0.04),
        "camber_pos":    (0.30, 0.50),
        "thick_root":    (0.25, 0.45),
        "thick_tip":     (0.10, 0.20),
        "pitch":         (-3.0, 5.0),
    }


def bounds_arrays(R):
    b = gene_bounds(R)
    return (np.array([b[g][0] for g in GENE_NAMES]),
            np.array([b[g][1] for g in GENE_NAMES]))


def repair(vec, R):
    """Force a gene vector to be physically consistent (inside bounds, sane shape)."""
    lo, hi = bounds_arrays(R)
    v = np.clip(np.asarray(vec, dtype=float), lo, hi)
    i = {g: k for k, g in enumerate(GENE_NAMES)}
    v[i["chord_max"]] = max(v[i["chord_max"]], v[i["chord_root"]])      # widest >= root
    v[i["chord_tip"]] = min(v[i["chord_tip"]], v[i["chord_max"]])
    v[i["twist_root"]] = max(v[i["twist_root"]], v[i["twist_tip"]] + 2)  # root twists more
    v[i["thick_root"]] = max(v[i["thick_root"]], v[i["thick_tip"]])      # root thicker
    return v


def preset_designs(R=40.0, hub=2.0):
    """Three different, reasonable starting designs for the first milestone."""
    base = BladeParams(
        name="1 Baseline", rotor_radius=R, hub_radius=hub,
        chord_root=0.060 * R, chord_max=0.100 * R, chord_max_pos=0.18,
        chord_tip=0.020 * R, twist_root=25.0, twist_tip=0.0, twist_exp=2.8,
        camber=0.02, camber_pos=0.4, thick_root=0.36, thick_tip=0.15)
    wide = BladeParams(
        name="2 Wide chord", rotor_radius=R, hub_radius=hub,
        chord_root=0.070 * R, chord_max=0.105 * R, chord_max_pos=0.25,
        chord_tip=0.026 * R, twist_root=22.0, twist_tip=1.0, twist_exp=2.2,
        camber=0.03, camber_pos=0.4, thick_root=0.40, thick_tip=0.18)
    slim = BladeParams(
        name="3 Slim high-twist", rotor_radius=R, hub_radius=hub,
        chord_root=0.050 * R, chord_max=0.075 * R, chord_max_pos=0.15,
        chord_tip=0.012 * R, twist_root=32.0, twist_tip=0.0, twist_exp=3.2,
        camber=0.015, camber_pos=0.4, thick_root=0.32, thick_tip=0.13)
    return [base, wide, slim]


def random_design(R, hub, rng, name="Random"):
    lo, hi = bounds_arrays(R)
    v = repair(rng.uniform(lo, hi), R)
    return BladeParams.from_vector(v, R, hub, name)


def random_designs(n, R, hub, seed=42):
    """n random designs, reproducible thanks to the seed."""
    rng = np.random.default_rng(seed)
    return [random_design(R, hub, rng, f"Random {i + 1}") for i in range(n)]
