"""Примеры из README (docs/examples) остаются рабочими."""
import importlib.util
import pathlib

from agvmethod.adapters.base import SimulatorAdapter
from agvmethod.adapters.contract_files import ManualAdapter
from agvmethod.config import MethodConfig
from agvmethod.contract import read_bundle
from agvmethod.optimizers import RandomSearchOptimizer
from agvmethod.pipeline import run_methodology
from agvmethod.plans import thesis_plan

EX = pathlib.Path(__file__).resolve().parents[1] / "docs" / "examples"


def test_minimal_bundle_is_valid_and_runs():
    exps, runs = read_bundle(EX / "minimal_bundle")
    assert [(e.exp_id, e.level) for e in exps] == [("base", "R"), ("chk-A", "A"), ("chk-P", "P")]
    assert len(runs) == 1 and len(runs[0].evaluations) == 2
    m = ManualAdapter(str(EX / "minimal_bundle"))
    res = run_methodology(m, m.optimizer, thesis_plan(), MethodConfig())
    assert res.norms2 == {"P": 471.0, "S": 371.0}
    assert sum("НЕКОРРЕКТЕН" in e.verdict for e in res.trace.entries) == 3     # нормативы прогонов ≠ этапу 2


def test_custom_adapter_example():
    spec = importlib.util.spec_from_file_location("my_adapter", EX / "my_adapter.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = mod.MySimulatorAdapter(master_seed=1)
    assert isinstance(a, SimulatorAdapter)
    res = run_methodology(a, RandomSearchOptimizer(a, mod.RANGES, n_points=15, n_reps=5), mod.MY_PLAN, MethodConfig())
    assert res.solution is not None and res.requirements[0]["requirement"] == "4 AGV"
