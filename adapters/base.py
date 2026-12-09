"""Интерфейс адаптера среды моделирования и общий адаптер к сохранённым результатам."""
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from ..contract import ExperimentResult, NotAvailable  # noqa: F401 (NotAvailable — реэкспорт для адаптеров)


@dataclass(frozen=True)
class Capabilities:
    name: str
    offline: bool                       # True — результаты берутся из сохранённых данных
    max_model_time_s: float | None = None
    max_opt_iterations: int | None = None
    max_opt_params: int | None = None
    data_levels: str = "R"              # какие уровни контракта выдаёт адаптер
    note: str = ""


@runtime_checkable
class SimulatorAdapter(Protocol):
    capabilities: Capabilities

    def run(self, point, n_reps, seed_policy, series=None) -> ExperimentResult:
        """Выполнить (или найти) n_reps репликаций точки point.

        seed_policy: "independent" — независимые случайные начальные значения (проверка, этап 6);
        "crn" — общие случайные числа (оптимизация, этап 5). series — назначение прогона
        (base / check / sensitivity / scan); среда моделирования может его игнорировать."""


class StoreAdapter:
    """Адаптер к набору уже выполненных экспериментов (логи, пакет файлов, ручной режим)."""

    SERIES = {"check": ["check", "sensitivity"]}   # порядок поиска серий
    MAX_RTOL = 0.05                                  # предел приближённого совпадения точки

    def __init__(self, experiments, opt_runs, capabilities):
        self.experiments, self.opt_runs, self.capabilities = list(experiments), list(opt_runs), capabilities

    def inventory(self):
        return self.experiments, self.opt_runs

    def run(self, point, n_reps, seed_policy, series=None):
        for s in self.SERIES.get(series, [series]):
            pool = [(point.max_rel_dev(e.actual_point), i, e) for i, e in enumerate(self.experiments)
                    if e.series == s and _chargers_ok(point, e.actual_point)]
            pool = [x for x in pool if x[0] <= self.MAX_RTOL]
            if not pool:
                continue
            best = min(d for d, _, _ in pool)
            same = [x for x in pool if x[0] <= best + 1e-12]
            if s == "base" and len(same) > 1:
                # база этапа 2 — серия, по которой назначались нормативы (в прогонах нормативы ещё не заданы);
                # повторные серии базы, выполненные при уже заданных нормативах, — справочные
                setting = [x for x in same if not applied_norms(x[2])]
                same = setting or same
            d, i, e = same[-1]                       # при повторах — последний (более поздний) прогон
            note = f"в данных есть более ранние прогоны той же точки ({len(same) - 1}); взят последний"
            if len(same) > 1 and note not in e.notes:
                e.notes = e.notes + [note]
            return e
        raise NotAvailable(f"нет прогона в данных (серия {series})")


def applied_norms(exp):
    """Наборы нормативов (T95_P, T95_S), при которых среда считала доли опозданий в эксперименте
    (кортеж пар; пустой — нормативы в прогонах не заданы: нет значений, 0 или -1)."""
    src = [r.applied for r in exp.replications] or ([exp.summary.applied] if exp.summary else [])
    vals = {(a.get("norm_P_s"), a.get("norm_S_s")) for a in src}
    return tuple(sorted(v for v in vals if v[0] and v[1] and v[0] > 0 and v[1] > 0))


def _chargers_ok(req, got):
    a, b = req.get("chargers"), got.get("chargers")
    return a is None or b is None or a == b


class StoreOptimizer:
    """Оптимизатор, результаты которого уже сохранены (OptQuest из логов, пакет файлов)."""

    def __init__(self, opt_runs):
        self.opt_runs = list(opt_runs)

    def optimize(self, norms, cfg, e0, n_range=None, n_fixed=None):
        if n_fixed is not None:
            return [r for r in self.opt_runs if r.n_range == (n_fixed, n_fixed)]
        return [r for r in self.opt_runs if r.n_range is None or r.n_range[0] != r.n_range[1]]
