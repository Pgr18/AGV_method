"""Встроенный оптимизатор этапа 5: случайный поиск по характеристикам при каждом N
на общих случайных числах. Работает с любым адаптером (интерфейс SimulatorAdapter)."""
import random

from .contract import Evaluation, OptimizationRun, Point
from .core.stage5 import candidates


class RandomSearchOptimizer:
    def __init__(self, adapter, ranges, n_points=20, n_reps=5, seed=7):
        self.adapter, self.ranges = adapter, ranges
        self.n_points, self.n_reps, self.seed = n_points, n_reps, seed

    def optimize(self, norms, cfg, e0, n_range=None, n_fixed=None):
        lo, hi = (n_fixed, n_fixed) if n_fixed is not None else n_range
        rng = random.Random(self.seed + 31 * lo + hi)
        evals = []
        for n in range(lo, hi + 1):
            for _ in range(self.n_points):
                p = Point.make(n, **{k: round(rng.uniform(a, b), 3) for k, (a, b) in self.ranges.items()})
                e = self.adapter.run(p, self.n_reps, "crn", series="opt")
                evals.append(Evaluation(p, e.replications, len(evals)))
        run = OptimizationRun(f"rs{lo}-{hi}", f"Случайный поиск N {lo}–{hi}", evals, (lo, hi), source="встроенный")
        best = candidates(run, norms, e0, cfg)
        if best:
            run.declared_best, run.declared_objective = best[0].point, best[0].J
        return [run]
