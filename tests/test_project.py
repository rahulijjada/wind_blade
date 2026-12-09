"""Run with:  pytest -q      (from the project folder)"""
import sys, tempfile
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import OperatingConditions, Constraints, BETZ_LIMIT
from design.blade_geometry import (BladeParams, blade_mesh, mesh_volume, naca4_contour,
                                   chord_distribution, twist_distribution)
from design.blade_generator import preset_designs, random_designs
from design.export import stl_ascii
from aerodynamics.performance_calculator import evaluate_aero
from optimization.fitness_function import evaluate_design
from optimization.genetic_algorithm import run_ga, GAConfig
from simulation import cfd_simulation as cfd

OPS = OperatingConditions()
CONS = Constraints()


def test_naca_trailing_edge_closed_and_thickness():
    c = naca4_contour(0.02, 0.4, 0.12, 80)
    assert np.allclose(c[0], [1.0, 0.0], atol=2e-3)                 # TE at x=1
    assert 0.11 < c[:, 1].max() - c[:, 1].min() < 0.14              # ~12 % thick (+camber)


def test_mesh_is_closed_with_outward_normals():
    for p in preset_designs():
        v, f = blade_mesh(p)
        assert mesh_volume(v, f) > 0
        edges = {}
        for tri in f:
            for a, b in ((0, 1), (1, 2), (2, 0)):
                e = tuple(sorted((tri[a], tri[b])))
                edges[e] = edges.get(e, 0) + 1
        assert all(n == 2 for n in edges.values())                  # watertight


def test_chord_and_twist_shapes():
    p = BladeParams()
    x = np.linspace(0, 1, 50)
    assert np.all(np.diff(twist_distribution(p, x)) <= 1e-12)       # twist falls to tip
    assert chord_distribution(p, 1.0) < chord_distribution(p, p.chord_max_pos)


def test_betz_limit_never_exceeded_on_many_designs():
    ds = preset_designs() + random_designs(200, OPS.rotor_radius, OPS.hub_radius, seed=1)
    for d in ds:
        for tsr in (5, 7, 9):
            a = evaluate_aero(d, OPS, omega=tsr * OPS.wind_speed / OPS.rotor_radius)
            assert 0 <= a["cp"] < BETZ_LIMIT or a["cp"] < 0


def test_power_scales_with_wind_cubed_at_constant_tsr():
    p = preset_designs()[0]
    cps = []
    for V in (6.0, 10.0, 14.0):
        o = OperatingConditions(wind_speed=V, rotational_speed_rpm=16.7 * V / 10)
        cps.append(evaluate_aero(p, o)["cp"])
    assert max(cps) - min(cps) < 0.01                               # same Cp => P ~ V^3


def test_bem_converges_for_presets():
    assert all(evaluate_aero(p, OPS)["converged"] for p in preset_designs())


def test_penalty_for_constraint_violation():
    p = preset_designs()[0]
    ok = evaluate_design(p, OPS, CONS)
    tight = evaluate_design(p, OPS, Constraints(max_chord=2.0))
    assert ok["feasible"] and not tight["feasible"] and tight["fitness"] < ok["fitness"]


def test_ga_reproducible_and_not_worse_than_seed():
    base = preset_designs()[0]
    cfg = GAConfig(population=16, generations=6, seed=7)
    r1 = run_ga(OPS, CONS, cfg, seed_designs=[base])
    r2 = run_ga(OPS, CONS, cfg, seed_designs=[base])
    assert r1.best_eval["fitness"] == r2.best_eval["fitness"]
    assert r1.best_eval["fitness"] >= evaluate_design(base, OPS, CONS)["fitness"] - 1e-12
    r3 = run_ga(OPS, CONS, GAConfig(population=16, generations=6, seed=8), seed_designs=[base])
    assert not np.allclose(r1.best_params.to_vector(), r3.best_params.to_vector())


def test_stl_format():
    s = stl_ascii(preset_designs()[0], 10, 10)
    assert s.startswith("solid") and "endsolid" in s
    assert s.count("facet normal") == s.count("endfacet") > 100


def test_cfd_case_and_honest_results():
    with tempfile.TemporaryDirectory() as d:
        case = cfd.prepare_case(preset_designs()[0], OPS, Path(d) / "case")
        for f in ["system/controlDict", "system/snappyHexMeshDict", "0/U", "constant/triSurface/blade.stl"]:
            assert (case / f).exists()
        res = cfd.read_results(case)
        assert res["status"] == "not_run" and res["source"] is None   # never fakes CFD numbers
