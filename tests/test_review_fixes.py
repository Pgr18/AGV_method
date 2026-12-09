"""Тесты к исправлениям по результатам код-ревью (review/code_review.md)."""
import ast
import csv
import json
import os
import pathlib
import shutil

import pytest

from agvmethod.adapters.anylogic_logs import AnyLogicLogAdapter, parse_A
from agvmethod.cli import main
from agvmethod.config import MethodConfig
from agvmethod.contract import (ContractError, ExperimentResult, FlowResult, Point, PointSummary, ReplicationResult,
                                Stat, json_schema, read_bundle, write_bundle)
from agvmethod.core.stage2 import norms_from_base
from agvmethod.core.stage6 import Verdict, accept, analyze_char, infer_by_monotonicity
from agvmethod.core.stats import mean_ci, round_half_up

CFG = MethodConfig()
PT = Point.make(5, speed=1.9, accel=0.5, decel=3.0, turn_rate=2.9)
PKG = pathlib.Path(__file__).resolve().parents[1]
DATA = os.path.join(os.path.dirname(__file__), "..", "..", "p95", "WH_AGV_p95_context")


# ---------------------------------------------------------------- ядро
def test_summary_without_applied_norm_is_undetermined():
    """Ошибка: abs(NaN - T) > 1e-9 ложно, и сводка без норматива считалась рассчитанной при T."""
    s = PointSummary("P", 10, {"late_P": Stat(0.01, 0.005), "late_S": Stat(0.01, 0.005)}, 1.0, 0.05,
                     {"P": 0.0, "S": 0.0}, applied={})
    v = accept(ExperimentResult(PT, PT, "check", "independent", [], s), {"P": 469.0, "S": 285.0}, CFG)
    assert v.accepted is None and len(v.reasons) == 2


def test_missing_sensitivity_step_breaks_tolerance():
    """Ошибка: шаг ±10 % без данных пропускался, и допуск «перепрыгивал» его (ложная устойчивость)."""
    ok = Verdict(True, "R")
    rows = {-0.2: (ok, {}), 0.2: (ok, {})}                    # ±10 % не просчитаны
    sc = analyze_char("speed", {}, rows, CFG)
    assert sc.tol == (0.0, 0.0) and sc.robust is None
    full = {s: (ok, {}) for s in CFG.sens_steps}
    assert analyze_char("speed", {}, full, CFG).robust is True


def test_round_half_up_for_norms():
    assert round(284.5) == 284 and round_half_up(284.5) == 285      # round() Python — к чётному
    assert round_half_up(467.77) == 468 and round_half_up(284.54) == 285


def _rep(times, t0=0.0, te=10000.0):
    arr = [t0 + i * 10.0 for i in range(len(times))]
    f = FlowResult(arr=arr, done=[a + d for a, d in zip(arr, times)], backlog=0.0)
    return ReplicationResult(PT, 0, 1, "independent", t0, te, {"P": f, "S": f})


def test_norms_from_base_reports_bad_input():
    with pytest.raises(ValueError, match="≥ 2 репликаций"):
        norms_from_base([_rep([100.0] * 20)], CFG)
    empty = _rep([100.0] * 20, t0=5000.0, te=5100.0)              # когорта [t0; t_end-600] пуста
    with pytest.raises(ValueError, match="p95 потока P не определён"):
        norms_from_base([empty, empty], CFG)
    with pytest.raises(ValueError):
        mean_ci([])


def test_monotonicity_ignores_points_without_char():
    out = infer_by_monotonicity([Point.make(4, speed=1.8)], [Point.make(4, accel=1.0), Point.make(4, speed=1.9)], CFG)
    assert out[0][1] is False


def test_core_does_not_import_adapters_or_drivers():
    """Разделение ядра и адаптеров: core импортирует только stdlib, scipy, свои модули и contract."""
    allowed_rel = {"stats", "stage2", "stage5", "stage6", "trace"}
    for py in (PKG / "core").glob("*.py"):
        for node in ast.walk(ast.parse(py.read_text(encoding="utf-8"))):
            if isinstance(node, ast.ImportFrom) and node.level:
                mod = node.module or ""
                assert (node.level == 1 and mod in allowed_rel) or (node.level == 2 and mod == "contract"), \
                    f"{py.name}: from {'.' * node.level}{mod}"
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
                assert all(n.split(".")[0] in {"math", "csv", "io", "dataclasses", "typing", "scipy"}
                           for n in names), f"{py.name}: {names}"


# ---------------------------------------------------------------- контракт
def _bundle(tmp_path):
    reps = [_rep([100.0 + i] * 30) for i in range(3)]
    for i, r in enumerate(reps):
        r.rep = i
    write_bundle(tmp_path, [ExperimentResult(PT, PT, "base", "independent", reps, exp_id="b")])
    return tmp_path


def test_bundle_optional_fields_may_be_absent(tmp_path):
    """Ошибка: поля, необязательные по схеме (source, notes, summary, label …), давали KeyError."""
    p = _bundle(tmp_path)
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    for k in ("source", "notes", "summary"):
        meta["experiments"][0].pop(k)
    meta.pop("optimization_runs")
    (p / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    exps, runs = read_bundle(p)
    assert len(exps[0].replications) == 3 and exps[0].source == "" and runs == []


def test_bundle_errors_name_file_and_line(tmp_path):
    p = _bundle(tmp_path)
    rows = list(csv.reader((p / "replications.csv").open(encoding="utf-8"), delimiter=";"))
    rows[2][rows[0].index("t_end_s")] = "abc"
    with (p / "replications.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f, delimiter=";").writerows(rows)
    with pytest.raises(ContractError, match=r"replications\.csv, строка 3"):
        read_bundle(p)


def test_bundle_rejects_bad_version_unknown_char_and_dangling_ref(tmp_path):
    p = _bundle(tmp_path)
    meta = json.loads((p / "meta.json").read_text(encoding="utf-8"))
    for patch, msg in ((lambda m: m.update(version="2.0"), "неподдерживаемый контракт"),
                       (lambda m: m["experiments"][0]["point"]["chars"].update(wheel=1.0), "неизвестные характеристики"),
                       (lambda m: m.update(optimization_runs=[{"run_id": "r", "evaluations":
                                                               [{"exp_id": "nope", "iteration": 0}]}]), "без репликаций")):
        m = json.loads(json.dumps(meta))
        patch(m)
        (p / "meta.json").write_text(json.dumps(m), encoding="utf-8")
        with pytest.raises(ContractError, match=msg):
            read_bundle(p)


def test_schema_file_matches_code():
    assert json.loads((PKG / "contract_schema.json").read_text(encoding="utf-8")) == json_schema()


# ---------------------------------------------------------------- адаптер AnyLogic: обрезанные логи
def test_parse_A_rejects_truncated_line():
    with pytest.raises(ValueError):
        parse_A("[A] t=17999.999 N_AGV=9 nChg=3 V=1.0 ACC=0.5 DEACC=0.5 ROT=0.6 | OFFERED(win", "independent", 0)
    with pytest.raises(ValueError):
        parse_A("[A] t=17999.999 garbage", "independent", 0)


@pytest.mark.skipif(not os.path.isdir(DATA), reason="нет логов AnyLogic")
def test_truncated_log_is_loaded_with_note(tmp_path):
    (tmp_path / "logs").mkdir()
    src = next(pathlib.Path(DATA, "logs").glob("02_*.txt"))
    lines = src.read_text(encoding="utf-8").splitlines(keepends=True)
    last_a = max(i for i, s in enumerate(lines) if s.startswith("[A]"))
    lines[last_a] = lines[last_a][:60] + "\n"                     # обрыв строки при копировании лога
    (tmp_path / "logs" / src.name).write_text("".join(lines), encoding="utf-8")
    exps = AnyLogicLogAdapter(str(tmp_path)).experiments
    assert exps and any("пропущено некорректных строк лога: 1" in n for e in exps for n in e.notes)


# ---------------------------------------------------------------- CLI
def test_cli_errors_are_reported_not_raised(tmp_path, capsys):
    assert main(["run", "--adapter", "contract"]) == 2
    assert main(["run", "--adapter", "anylogic-logs", "--data", str(tmp_path / "none")]) == 2
    (tmp_path / "meta.json").write_text("{", encoding="utf-8")
    assert main(["run", "--adapter", "contract", "--data", str(tmp_path)]) == 2
    assert "ошибка" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["export", "--adapter", "reference", "--to", str(tmp_path / "x")])


def test_cli_schema_prints_valid_json(capsys):
    assert main(["schema"]) == 0
    assert json.loads(capsys.readouterr().out)["title"].startswith("agvmethod-contract")


@pytest.mark.skipif(not os.path.isdir(DATA), reason="нет логов AnyLogic")
def test_cli_run_writes_outputs(tmp_path, capsys):
    assert main(["run", "--adapter", "anylogic-logs", "--data", DATA, "--out", str(tmp_path)]) == 0
    assert (tmp_path / "requirements.csv").read_text(encoding="utf-8").startswith("param;unit;")
    capsys.readouterr()
    shutil.rmtree(tmp_path)
