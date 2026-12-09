"""Регрессия: конвейер по реальным логам AnyLogic воспроизводит решения ВКР."""
import os

import pytest

from agvmethod.adapters.anylogic_logs import AnyLogicLogAdapter
from agvmethod.config import MethodConfig
from agvmethod.core.stage2 import p95
from agvmethod.core.stage6 import accept
from agvmethod.pipeline import run_methodology
from agvmethod.plans import thesis_plan

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "p95", "WH_AGV_p95_context")
pytestmark = pytest.mark.skipif(not os.path.isdir(DATA), reason="нет логов AnyLogic")


@pytest.fixture(scope="module")
def result():
    a = AnyLogicLogAdapter(DATA)
    return a, run_methodology(a, a.optimizer, thesis_plan(), MethodConfig())


def entries(res, rule_part):
    return [e for e in res.trace.entries if rule_part in e.rule]


def test_raw_records_match_simulator_per_replication_p95(result):
    a, _ = result
    base = a.run(thesis_plan().base_point, 10, "independent", "base")
    for r in base.replications:
        for fl in ("P", "S"):
            assert p95(r, fl, MethodConfig())[0] == pytest.approx(r.flows[fl].p95_s, abs=0.051)


def test_norms(result):
    _, res = result
    assert res.norms2 == {"P": 468.0, "S": 285.0}            # по сырым временам: 467,77 → 468; 284,54 → 285
    sv = entries(res, "сверка со сводкой среды")[0].verdict
    assert "T95_P = 469 с" in sv and "T95_S = 285 с" in sv   # по сводке [R] AnyLogic: 468,61 → 469
    assert res.solution.norms == {"P": 469.0, "S": 285.0}    # применённые в прогонах


def test_invalid_runs_detected(result):
    _, res = result
    bad = [e for e in res.trace.entries if "НЕКОРРЕКТЕН" in e.verdict]
    srcs = " ".join(e.inputs for e in bad)
    assert "03_Optimization1" in srcs and "05_BestCheck" in srcs and len(bad) == 2


def test_candidate_4agv_rejected_then_5agv_accepted(result):
    _, res = result
    acc = entries(res, "6.1 приёмка")
    assert "N=4" in acc[0].inputs and "0.0739 (верх. 0.1548)" in acc[0].inputs and acc[0].verdict == "НЕДОПУСТИМО"
    assert "speed=1.972" in acc[1].inputs and acc[1].verdict == "ДОПУСТИМО"
    assert "N=5" in acc[2].inputs and "08_BestCheck" in acc[2].inputs and acc[2].verdict == "ДОПУСТИМО"


def test_sensitivity_verdicts(result):
    _, res = result
    rob = entries(res, "6.3 устойчивость")
    assert "НЕУСТОЙЧИВО" in rob[0].verdict and "speed: допуск +0%…+20%" in rob[0].inputs
    assert "УСТОЙЧИВО → решение принято" == rob[1].verdict
    assert all(sc.tol == (-0.2, 0.2) for sc in res.solution.sens.values())
    assert "N = 5 минимально" in entries(res, "6.5 минимальность")[0].verdict


def test_speed_border_and_requirement(result):
    _, res = result
    b = res.solution.scans["speed"]
    assert (b.rejected, b.accepted, b.requirement) == (1.4, 1.5, 1.7)
    alt = [e for e in entries(res, "граница и требование") if "scan-alt" in e.rule][0]
    assert "(1.4; 1.5] → требование ≥ 1.7" in alt.verdict


def test_requirements_table(result):
    _, res = result
    req = {r["param"]: r["requirement"] for r in res.requirements}
    assert req["Размер парка"] == "5 AGV"
    assert req["маршевая скорость V"] == "не менее 1,7"
    assert req["ускорение a"] == "не менее 0,5"
    assert req["число зарядных станций"] == "3"
    assert "469 с" in req["Уровень обслуживания"] and "285 с" in req["Уровень обслуживания"]


def test_base_late_shares_match_thesis(result):
    a, res = result
    base = a.run(thesis_plan().base_point, 10, "independent", "base")
    v = accept(base, {"P": 469.0, "S": 285.0}, MethodConfig())
    (mp, up, _), (ms, us, _) = v.flows["P"], v.flows["S"]
    assert (round(mp, 3), round(up, 3), round(ms, 3), round(us, 3)) == (0.036, 0.099, 0.035, 0.048)
    assert v.accepted is False


def test_one_sided_acceptance_gives_same_decisions():
    """Критерий этапа 6 в РПЗ — односторонний ДИ; в сводках AnyLogic — двусторонний. Решения совпадают."""
    a = AnyLogicLogAdapter(DATA)
    r1 = run_methodology(a, a.optimizer, thesis_plan(), MethodConfig())
    r2 = run_methodology(a, a.optimizer, thesis_plan(), MethodConfig(ci_two_sided_accept=False))
    assert [e.verdict for e in r1.trace.entries] == [e.verdict for e in r2.trace.entries]
    assert r1.trace.render() != r2.trace.render()            # различаются только числа верхних границ
