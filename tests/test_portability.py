"""Независимость от среды: инвариантность протокола, ручной режим, эталонная модель, conformance."""
import os

import pytest

from agvmethod.adapters.anylogic_logs import AnyLogicLogAdapter
from agvmethod.adapters.base import NotAvailable
from agvmethod.adapters.contract_files import ContractFileAdapter, ManualAdapter
from agvmethod.adapters.reference import ReferenceDESAdapter
from agvmethod.config import MethodConfig
from agvmethod.conformance import conformance
from agvmethod.contract import write_bundle
from agvmethod.optimizers import RandomSearchOptimizer
from agvmethod.pipeline import run_methodology
from agvmethod.plans import RANGES, reference_plan, thesis_plan

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "p95", "WH_AGV_p95_context")
needs_logs = pytest.mark.skipif(not os.path.isdir(DATA), reason="нет логов AnyLogic")
CFG = MethodConfig()


@needs_logs
def test_same_data_two_adapters_identical_trace(tmp_path):
    a = AnyLogicLogAdapter(DATA)
    write_bundle(tmp_path, a.experiments, a.opt_runs)
    b = ContractFileAdapter(str(tmp_path))
    ra = run_methodology(a, a.optimizer, thesis_plan(), CFG)
    rb = run_methodology(b, b.optimizer, thesis_plan(), CFG)
    assert ra.trace.render() == rb.trace.render()
    assert ra.requirements == rb.requirements


def test_manual_adapter_writes_plan(tmp_path):
    m = ManualAdapter(str(tmp_path))
    with pytest.raises(NotAvailable):
        run_methodology(m, m.optimizer, thesis_plan(), CFG)   # базы нет — алгоритм останавливается на этапе 2
    assert m.write_plan(str(tmp_path / "plan.csv")) == 1
    text = (tmp_path / "plan.csv").read_text(encoding="utf-8")
    assert "base;9;1.0;0.5;0.5;0.6;;10;independent" in text


def test_reference_adapter_end_to_end_and_reproducible():
    def go():
        a = ReferenceDESAdapter(master_seed=11)
        return run_methodology(a, RandomSearchOptimizer(a, RANGES, n_points=12), reference_plan(), CFG)
    r1, r2 = go(), go()
    assert r1.trace.render() == r2.trace.render()            # детерминизм при одинаковых seed
    assert r1.solution is not None and r1.requirements[0]["param"] == "Размер парка"
    assert any(e.stage == "8" for e in r1.trace.entries)


@needs_logs
def test_conformance_anylogic_vs_reference_differs():
    base = thesis_plan().base_point
    a = AnyLogicLogAdapter(DATA).run(base, 10, "independent", "base")
    b = ReferenceDESAdapter(master_seed=2026).run(base, 10, "independent", "base")
    rows, verdict = conformance(a, b, {"P": 469.0, "S": 285.0}, CFG)
    assert verdict == "различается"                           # модели разные — среды не взаимозаменяемы
    a2 = AnyLogicLogAdapter(DATA).run(base, 10, "independent", "base")
    rows, verdict = conformance(a, a2, {"P": 469.0, "S": 285.0}, CFG)
    # одни и те же данные не отвергаются, но 10 репликаций AnyLogic не хватает для доказательства эквивалентности
    assert verdict == "не определено" and all(abs(r.ci[0] + r.ci[1]) < 1e-9 for r in rows)
    assert max(r.n_needed for r in rows) > 10


def test_conformance_positive_control_low_noise():
    import random
    from agvmethod.contract import ExperimentResult, FlowResult, Point, ReplicationResult

    def exp(seed):
        rnd, reps = random.Random(seed), []
        for i in range(30):
            fl = {}
            for f in ("P", "S"):
                arr = [100.0 * k for k in range(150)]
                fl[f] = FlowResult(arr=arr, done=[a + rnd.uniform(100, 200) for a in arr], backlog=0.0)
            reps.append(ReplicationResult(Point.make(5), i, i, "independent", 0.0, 16000.0, fl))
        return ExperimentResult(Point.make(5), Point.make(5), "base", "independent", reps)
    rows, verdict = conformance(exp(1), exp(2), {"P": 469.0, "S": 285.0}, CFG)
    assert verdict == "эквивалентно"
