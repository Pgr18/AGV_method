"""Модульные тесты правил ядра на синтетических данных."""
import random

import pytest

from agvmethod.config import MethodConfig
from agvmethod.contract import (ExperimentResult, Evaluation, FlowResult, OptimizationRun, Point, PointSummary,
                                ReplicationResult, Stat)
from agvmethod.core.stage2 import late_counts, norms_from_base, p95
from agvmethod.core.stage5 import candidates, validate_run
from agvmethod.core.stage6 import accept, border_scan, infer_by_monotonicity, tolerance
from agvmethod.core.stats import mean_ci, upper_bound_from_mean

CFG = MethodConfig()
PT = Point.make(4, speed=1.9, accel=0.5, decel=3.0, turn_rate=2.9)


def rep_from_times(times_p, times_s=None, t0=0.0, te=10000.0, backlog=0.0, unfinished_p=()):
    """Репликация уровня R: операции поступают равномерно, times — длительности."""
    def flow(times, unf=()):
        arr = [t0 + i * (te - t0 - 1000) / len(times) for i in range(len(times))]
        done = [a + d for a, d in zip(arr, times)]
        for a in unf:
            arr.append(a)
            done.append(None)
        return FlowResult(arr=arr, done=done, backlog=backlog)
    return ReplicationResult(PT, 0, 1, "independent", t0, te,
                             {"P": flow(times_p, unfinished_p), "S": flow(times_s or times_p)}, 0.7, 9.0)


def test_unfinished_old_operation_counts_as_late():
    # 20 быстрых операций + 1 незавершённая, поступившая за 600 с до конца: при T = 500 она опоздала
    r = rep_from_times([100.0] * 20, unfinished_p=[9400.0])
    k, n = late_counts(r.flows["P"], r.t_warmup_s, r.t_end_s, 500.0)
    assert (k, n) == (1, 21)
    # незавершённая, поступившая позже t_end - T, в когорту не входит (исход ещё неизвестен)
    k, n = late_counts(r.flows["P"], r.t_warmup_s, r.t_end_s, 700.0)
    assert (k, n) == (0, 20)


def test_p95_rank_and_censoring():
    r = rep_from_times([float(i) for i in range(1, 101)])
    assert p95(r, "P", CFG) == (95.0, False)                 # ⌈0,95·100⌉ = 95-й элемент
    r2 = rep_from_times([10.0] * 10, unfinished_p=[1000.0, 1100.0])
    v, cens = p95(r2, "P", CFG)
    # ранг ⌈0,95·12⌉ = 12 приходится на незавершённую: нижняя граница — 12-й элемент при замене
    # незавершённых их возрастом (9000 с), а не возраст самой молодой (8900 с) — граница точнее и остаётся нижней
    assert cens and v == r2.t_end_s - 1000.0


def test_norm_is_rounded_upper_ci_bound():
    reps = [rep_from_times([100.0 + i] * 40) for i in range(10)]
    nb = norms_from_base(reps, CFG)
    m, hw, up = mean_ci(nb["P"].p95_per_rep)
    assert nb["P"].value == round(up) and nb["P"].upper == pytest.approx(up)


def _exp(late_shares, backlog=0.0):
    reps = []
    for x in late_shares:
        n = 200
        k = round(x * n)
        f = FlowResult(late_n=k, cohort_n=n, late_norm_s=469.0, backlog=backlog)
        reps.append(ReplicationResult(PT, 0, None, "independent", 0, 1, {"P": f, "S": f},
                                      applied={"norm_P_s": 469.0, "norm_S_s": 469.0}))
    return ExperimentResult(PT, PT, "check", "independent", reps)


def test_acceptance_by_aggregate_not_each_replication():
    norms = {"P": 469.0, "S": 469.0}
    # одна репликация с 7 % опозданий, остальные почти без опозданий: «в каждой» — нет, по агрегату — да
    assert accept(_exp([0.07] + [0.005] * 9), norms, CFG).accepted is True
    # большая средняя доля — отказ
    assert accept(_exp([0.24, 0.32, 0.064, 0.075] + [0.01] * 6), norms, CFG).accepted is False
    # баланс потоков проверяется в каждой репликации
    assert accept(_exp([0.0] * 10, backlog=0.08), norms, CFG).accepted is False
    # норматив, при котором среда считала доли, не совпадает — решения нет
    assert accept(_exp([0.0] * 10), {"P": 400.0, "S": 469.0}, CFG).accepted is None


def test_summary_levels_P_and_S():
    norms = {"P": 469.0, "S": 285.0}
    ap = {"norm_P_s": 469.0, "norm_S_s": 285.0}
    sP = PointSummary("P", 10, {"late_P": Stat(0.0739, 0.0809), "late_S": Stat(0.031, 0.0166)}, 0.6, 0.05,
                      None, ap)
    assert accept(ExperimentResult(PT, PT, "check", "independent", [], sP), norms, CFG).accepted is False
    sS = PointSummary("S", 10, {"late_P": Stat(0.0027), "late_S": Stat(0.0128)}, 1.0, 0.05, {"P": .01, "S": .01}, ap)
    v = accept(ExperimentResult(PT, PT, "check", "independent", [], sS), norms, CFG)
    assert v.accepted is True and v.flows["S"][1] < 0.05


def test_upper_bound_from_mean_is_conservative():
    rnd = random.Random(1)
    for _ in range(300):
        xs = [rnd.choice([0.0, 0.0, 0.0, rnd.uniform(0, 0.05)]) for _ in range(10)]
        m, _, up = mean_ci(xs)
        assert upper_bound_from_mean(m, 10, 0.05) >= up - 1e-12


def test_tolerance_and_border():
    assert tolerance({-0.2: False, -0.1: False, 0.1: True, 0.2: True}) == (0.0, 0.2)
    assert tolerance({-0.2: True, -0.1: True, 0.1: True, 0.2: None}) == (-0.2, 0.1)
    b = border_scan([(1.4, False), (1.5, True), (1.6, True), (1.7, True), (2.0, True)], CFG)
    assert (b.rejected, b.accepted, b.requirement) == (1.4, 1.5, 1.7)       # 1,5·1,1 = 1,65 → 1,7
    assert border_scan([(1.0, True), (1.1, True)], CFG).rejected is None


def test_monotonicity_inference():
    rej = [Point.make(4, speed=1.9)]
    out = infer_by_monotonicity([Point.make(4, speed=1.89), Point.make(4, speed=2.0), Point.make(4, speed=2.2)],
                                rej, CFG)
    assert [v for _, v, _ in out] == [False, False, None]   # 2,0·0,9 = 1,8 ≤ 1,9 → неустойчива


def _run(identical, norm=469.0, n_reps=3):
    evs = []
    for i, p in enumerate([PT, PT.replace(speed=2.0)]):
        reps = []
        for j in range(n_reps):
            f = FlowResult(late_n=0, cohort_n=100, late_norm_s=norm, backlog=0.0,
                           p95_s=300.0 if identical else 300.0 + j)
            reps.append(ReplicationResult(p, j, None, "crn", 0, 1, {"P": f, "S": f}, objective=4.3 + i * 0.01,
                                          applied={"norm_P_s": norm, "norm_S_s": norm, "late_max": 0.1}))
        evs.append(Evaluation(p, reps, i))
    return OptimizationRun("r", "r", evs, (4, 6), declared_best=PT.replace(speed=2.05), declared_objective=4.2)


def test_run_validity_checks():
    norms = {"P": 469.0, "S": 469.0}
    assert validate_run(_run(False), norms, CFG)[0] is True
    ok, issues, _ = validate_run(_run(True), norms, CFG)
    assert not ok and any("совпадают" in s for s in issues)
    ok, issues, _ = validate_run(_run(False, norm=0.0), norms, CFG)
    assert not ok and any("не задан" in s for s in issues)


def test_candidate_order_declared_best_first():
    c = candidates(_run(False), {"P": 469.0, "S": 469.0}, 13.956, CFG)
    assert c[0].point == PT.replace(speed=2.05) and [x.J for x in c[1:]] == sorted(x.J for x in c[1:])
