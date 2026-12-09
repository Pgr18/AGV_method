"""Адаптер эталонной модели (refsim): другая среда моделирования, тот же контракт."""
import random

from ..contract import ExperimentResult, FlowResult, ReplicationResult
from .base import Capabilities
from .refsim import simulate


class ReferenceDESAdapter:
    """Эталонная ДСМ на чистом Python. Выдаёт данные уровня R (сырые записи операций)."""
    capabilities = Capabilities("Эталонная ДСМ (refsim)", offline=False, data_levels="R",
                                note="без конфликтов на путях; зарядка упрощена; см. refsim.py")

    def __init__(self, master_seed=2026, crn_base=1000):
        self._rng, self.crn_base, self.calls = random.Random(master_seed), crn_base, 0

    def run(self, point, n_reps, seed_policy, series=None):
        self.calls += 1
        if seed_policy == "crn":
            seeds = [self.crn_base + i for i in range(n_reps)]
        else:
            seeds = [self._rng.randrange(1, 2 ** 31) for _ in range(n_reps)]
        reps = []
        for i, s in enumerate(seeds):
            r = simulate(point.n_agv, point.get("speed"), point.get("accel"), point.get("decel"),
                         point.get("turn_rate"), s)
            flows = {fl: FlowResult(arr=r[fl]["arr"], done=r[fl]["done"], backlog=r[fl]["backlog"],
                                    offered=r[fl]["offered"]) for fl in ("P", "S")}
            reps.append(ReplicationResult(point, i, s, seed_policy, r["t_warm"], r["t_end"], flows,
                                          r["util"], r["energy"]))
        return ExperimentResult(point, point, series or "", seed_policy, reps, source=f"refsim seeds {seeds[0]}…")
