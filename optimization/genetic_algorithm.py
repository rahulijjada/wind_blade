"""
Genetic Algorithm written from scratch with NumPy (no extra library needed).

Biology analogy:
  chromosome = list of 12 blade numbers      population = group of blades
  fitness    = Cp minus penalties            generation = one round of evolution
Steps per generation:
  1. SELECTION  - tournament: pick 3 random blades, the best one becomes a parent
  2. CROSSOVER  - blend two parents' numbers to make a child (BLX-alpha)
  3. MUTATION   - randomly nudge some numbers a little (Gaussian noise)
  4. ELITISM    - the best few blades always survive unchanged
A fixed random seed makes every experiment exactly reproducible.
"""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd

from design.blade_geometry import BladeParams
from design.blade_generator import bounds_arrays, repair
from optimization.fitness_function import evaluate_design


@dataclass
class GAConfig:
    population: int = 40
    generations: int = 30
    crossover_prob: float = 0.8
    mutation_prob: float = 0.2       # chance that EACH gene mutates
    mutation_sigma: float = 0.10     # size of nudge, as fraction of gene range
    tournament_size: int = 3
    elite: int = 2
    blx_alpha: float = 0.3
    seed: int = 42


@dataclass
class GAResult:
    best_params: BladeParams
    best_eval: dict
    history: pd.DataFrame
    config: GAConfig


def run_ga(ops, cons, cfg: GAConfig = None, seed_designs=None, progress=None):
    """
    Evolve blade designs.
    seed_designs : optional list of BladeParams inserted into generation 0
                   (e.g. the baseline) so the optimiser starts from known blades.
    progress     : optional callback(generation, total, best_fitness) for the UI.
    """
    cfg = cfg or GAConfig()
    rng = np.random.default_rng(cfg.seed)
    R, hub = ops.rotor_radius, ops.hub_radius
    lo, hi = bounds_arrays(R)
    span = hi - lo
    n_genes = len(lo)

    pop = np.array([repair(rng.uniform(lo, hi), R) for _ in range(cfg.population)])
    for k, d in enumerate(seed_designs or []):
        if k < cfg.population:
            pop[k] = repair(d.to_vector(), R)

    cache = {}
    def score(vec):
        key = tuple(np.round(vec, 6))
        if key not in cache:
            cache[key] = evaluate_design(BladeParams.from_vector(vec, R, hub), ops, cons)
        return cache[key]

    rows = []
    best_vec, best_ev = None, None
    for gen in range(cfg.generations + 1):
        evals = [score(v) for v in pop]
        fit = np.array([e["fitness"] for e in evals])
        order = np.argsort(-fit)
        if best_ev is None or fit[order[0]] > best_ev["fitness"]:
            best_vec, best_ev = pop[order[0]].copy(), evals[order[0]]
        rows.append(dict(generation=gen, best_fitness=fit[order[0]], mean_fitness=fit.mean(),
                         best_cp=evals[order[0]]["cp"],
                         feasible_fraction=np.mean([e["feasible"] for e in evals])))
        if progress:
            progress(gen, cfg.generations, float(best_ev["fitness"]))
        if gen == cfg.generations:
            break

        # ---- build the next generation
        new = [pop[i].copy() for i in order[:cfg.elite]]                 # elitism
        while len(new) < cfg.population:
            p1 = _tournament(pop, fit, cfg.tournament_size, rng)
            p2 = _tournament(pop, fit, cfg.tournament_size, rng)
            if rng.random() < cfg.crossover_prob:                         # crossover
                d = np.abs(p1 - p2)
                child = rng.uniform(np.minimum(p1, p2) - cfg.blx_alpha * d,
                                    np.maximum(p1, p2) + cfg.blx_alpha * d)
            else:
                child = p1.copy()
            mask = rng.random(n_genes) < cfg.mutation_prob                # mutation
            child = child + mask * rng.normal(0, cfg.mutation_sigma * span)
            new.append(repair(child, R))
        pop = np.array(new)

    best_params = BladeParams.from_vector(best_vec, R, hub, "AI-optimized")
    return GAResult(best_params, best_ev, pd.DataFrame(rows), cfg)


def _tournament(pop, fit, k, rng):
    idx = rng.integers(0, len(pop), size=k)
    return pop[idx[np.argmax(fit[idx])]]
