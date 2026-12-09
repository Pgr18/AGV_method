"""Исправления разбора логов AnyLogic (выпуск 1.1): классификация по содержимому, кодировки, nChg=-,
нормативы прогонов, итог оптимизатора, план по данным, недостающие данные и их сообщение.

Все данные — маленькие синтетические логи в формате модели WH_AGV (не данные пользователя)."""
import json
import os

import pytest

from agvmethod.adapters.anylogic_logs import AnyLogicLogAdapter, classify, parse_A, parse_best, read_text
from agvmethod.cli import main
from agvmethod.config import MethodConfig
from agvmethod.contract import Point
from agvmethod.core.stage5 import reps_differ
from agvmethod.pipeline import run_methodology
from agvmethod.service import make, parse_norms, parse_opt_best

CFG = MethodConfig()
DEMO = os.path.join(os.path.dirname(__file__), "..", "..", "p95", "WH_AGV_p95_context")


# ------------------------------------------------------------------ генератор синтетических логов
def a_line(n=5, chg="3", v=1.932, acc=0.5, dec=3.0, rot=2.854, late_p=(0, 188), late_s=(0, 90), p95=(190.0, 160.0),
           T=(469.0, 285.0), late_max=0.05, mean=(136.0, 99.0), backlog=(0.0, 0.0), energy=9.6, j=None, eps=0.0):
    tp, ts = T
    j = n + 0.5 * energy / 13.956 if j is None else j
    return (f"[A] t=17999.999 N_AGV={n} nChg={chg} V={v + eps} ACC={acc} DEACC={dec} ROT={rot} P_CHARGE=800.0 | "
            f"OFFERED(window)=194.0 srcHeld=0 srcHidden=0.0 | PLACE arrived=194 placed=194 | SHIP req=194 shipped=90 | "
            f"placementTime.mean={mean[0]} placeAllMean={mean[0]} shippingTime.mean={mean[1]} shipAllMean={mean[1]} "
            f"J={sum(mean)} | placeBacklog={backlog[0]} shipBacklog={backlog[1]} | ENERGY util=0.72 "
            f"energyPerBox={energy}Wh/box e/e0=0.69 (E0_REF=13.956) J2={j} | "
            f"TAIL P: p95={p95[0]} (n=186) late(T={tp})={late_p[0] / late_p[1]:.4f} ({late_p[0]}/{late_p[1]}) | "
            f"S: p95={p95[1]} (n=88) late(T={ts})={late_s[0] / late_s[1]:.4f} ({late_s[0]}/{late_s[1]}) | "
            f"REQ mode=1 FEASIBLE (REQ_MODE=1; DELTA=0.05 T_SLA_P=299.0 T_SLA_S=171.0 T95_P={tp} T95_S={ts} "
            f"LATE_MAX={late_max})")


def r_block(label, n, reps=10, late=(0.0, 0.0, 0.0, 0.0), T=(469.0, 285.0), q95=((190.0, 5.0), (160.0, 6.0))):
    lp, lpu, ls, lsu = late
    return [f"[R] {label} N_AGV={n} reps={reps} (среднее ± полуширина 95 % ДИ [нижняя; верхняя])",
            "[R]   placeBacklog = 0.004 ± 0.003 [0.001; 0.007]",
            "[R]   shipBacklog = 0.004 ± 0.003 [0.001; 0.007]",
            f"[R]   q95P - квантиль Q_LEVEL времени размещения, с = {q95[0][0]} ± {q95[0][1]} [0; 0]",
            f"[R]   q95S - квантиль Q_LEVEL времени отгрузки, с = {q95[1][0]} ± {q95[1][1]} [0; 0]",
            f"[R] процентиль: T95_P={T[0]} T95_S={T[1]} LATE_MAX=0.050 | lateP среднее {lp:.4f} (верх. {lpu:.4f}) OK | "
            f"lateS среднее {ls:.4f} (верх. {lsu:.4f}) OK | по агрегату: ДОПУСТИМО"]


def _shift_to_upper(xs, target):
    """Сдвиг значений так, чтобы верхняя граница 95 %-го ДИ среднего была равна target."""
    from agvmethod.core.stats import mean_ci
    return [x + target - mean_ci(xs)[2] for x in xs]


def base_log(T=(469.0, 285.0), upper=None):
    """База 9 AGV, 10 репликаций; p95 размещения 380–420 → норматив по ней ≈ 410 с (≠ 469).
    upper=(P, S) — подобрать p95 так, чтобы нормативы по базе были P и S (серия назначения нормативов)."""
    p95s = [380.0, 400.0, 420.0, 390.0, 410.0, 385.0, 395.0, 405.0, 415.0, 400.0]
    s95s = [280.0 + i % 3 for i in range(10)]
    if upper:
        p95s, s95s = _shift_to_upper(p95s, upper[0] - 0.4), _shift_to_upper(s95s, upper[1] - 0.4)
    lines = [a_line(9, "3", 1.0, 0.5, 0.5, 0.6, late_p=(4, 188), late_s=(4, 90), p95=(round(p, 3), round(q, 3)),
                    mean=(280.0, 172.0), energy=13.9, T=T) for p, q in zip(p95s, s95s)]
    return lines + r_block("BasePoint", 9, T=T, q95=((400.0, 9.0), (281.0, 1.0)))


def check_log(n=5, chg="2", v=1.7, acc=0.5, dec=2.24, rot=1.93, late_p=(0, 188), late_max=0.05):
    return [a_line(n, chg, v, acc, dec, rot, late_p=late_p, late_max=late_max, p95=(200.0 + i, 160.0 + i))
            for i in range(10)] + r_block("BestCheck", n)


def sens_log(n=5, center=(1.932, 0.5, 3.0, 2.854), bad_speed_below=None):
    """Таблица [S] Sensitivity: 17 точек; при bad_speed_below точки с V ниже — с опозданиями 30 %."""
    v, a, d, w = center
    hdr = ("[S] k param step N_AGV V ACC DEACC ROT placeAllMean shipAllMean energyPerBox fracOK maxPlace maxShip "
           "maxPlaceBacklog maxShipBacklog allOK lateP lateS q95P q95S")
    rows, k = [], 0
    pts = [("base", 0, (v, a, d, w))]
    for i, ch in enumerate(("V", "ACC", "DEACC", "ROT")):
        for st in (-20, -10, 10, 20):
            c = [v, a, d, w]
            c[i] = c[i] * (1 + st / 100)
            pts.append((ch, st, tuple(c)))
    for k, (ch, st, (pv, pa, pd, pw)) in enumerate(pts):
        bad = bad_speed_below is not None and pv < bad_speed_below
        late_p, frac = (0.30, 0.0) if bad else (0.0, 1.0)
        q95p = 200.0 * 1.932 / pv
        rows.append(f"[S] {k} {ch} {st:+d}% {n} {pv:.4f} {pa:.4f} {pd:.4f} {pw:.4f} 136.0 99.0 9.6 {frac:.2f} 140.0 "
                    f"104.0 0.0051 0.0102 {'НЕТ' if bad else 'ДА'} {late_p:.4f} 0.0000 {q95p:.1f} 160.0")
    last = pts[-1][2]
    blk = r_block("Sens", n)
    blk[0] = (f"[R] Sens i=16 param=ROT step=+20% N_AGV={n} V={last[0]:.4f} ACC={last[1]:.4f} DEACC={last[2]:.4f} "
              f"ROT={last[3]:.4f} reps=10 (среднее ± полуширина 95 % ДИ [нижняя; верхняя])")
    return blk + [f"[S] Sens сводка: N_AGV={n} база V={v:.4f} ACC={a:.4f} DEACC={d:.4f} ROT={w:.4f} шаги=[-0.2, -0.1, 0.1, 0.2] "
            f"точек=17 (ожидалось 17)", hdr] + rows


def opt_log_fixed_seed():
    """OptQuest при N = 5 с фиксированным seed: «разные» точки (возмущение 1e-8) с одинаковыми результатами."""
    return [a_line(5, "3", 1.39, 1.67, 2.87, 2.70, late_p=(69, 188), late_max=0.1, eps=e)
            for e in (0.0, 6e-8, 1.2e-7, 0.0)] + \
        [a_line(5, "3", 1.46, 2.77, 2.43, 2.96, late_p=(55, 187), late_max=0.1, eps=e) for e in (0.0, 5e-8)]


def write(path, lines, encoding="utf-8", bom=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = "\r\n".join(lines) + "\r\n"
    with open(path, "wb") as f:
        f.write((b"\xef\xbb\xbf" if bom else b"") + data.encode(encoding))


@pytest.fixture
def new_like(tmp_path):
    """Набор, похожий по составу на «новые» логи: база при уже заданных T95, оптимизация N=5 с фиксированным
    seed, совместная проверка минимальных значений, Sensitivity вокруг итоговой точки. Имена файлов —
    произвольные (не по схеме 02_/05_/09_), один файл — в cp1251, один — с BOM."""
    d = tmp_path / "new" / "logs"
    write(d / "base_again.txt", base_log())
    write(d / "optquest.txt", opt_log_fixed_seed())
    write(d / "minimum_point.txt", check_log(), encoding="cp1251")
    write(d / "sens_final.txt", sens_log(), bom=True)
    return str(tmp_path / "new")


@pytest.fixture
def old_like(tmp_path):
    """Набор «из ВКР» в миниатюре: база без нормативов (серия назначения), отклонённый 4 AGV, перебор V."""
    d = tmp_path / "old"
    base = [ln.replace("T95_P=469.0 T95_S=285.0", "T95_P=0.0 T95_S=0.0") for ln in base_log(upper=(469, 285))
            if ln.startswith("[A]")]
    write(d / "a.txt", base + ["[R] BasePoint N_AGV=9 reps=10 (среднее ± полуширина 95 % ДИ [нижняя; верхняя])"])
    write(d / "b.txt", check_log(4, "2", 1.8, 0.5, 3.0, 2.854, late_p=(40, 188)))
    scan = []
    for v in (1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0):
        lp = (30, 188) if v < 1.45 else (0, 188)
        scan += [a_line(5, "3", v, 0.5, 3.0, 2.9, late_p=lp, p95=(200.0 + i, 150.0 + i)) for i in range(10)]
        scan += r_block("N_AGV_Opt", 5)[:1] + r_block("N_AGV_Opt", 5)[1:]
    write(d / "c.txt", scan)
    return str(d)


# ------------------------------------------------------------------ разбор и классификация
def test_encodings_bom_and_cp1251(tmp_path):
    for enc, bom in (("utf-8", True), ("cp1251", False), ("utf-8", False)):
        p = tmp_path / f"x_{enc}_{bom}.txt"
        write(p, ["[R] процентиль: по агрегату: ДОПУСТИМО"], encoding=enc, bom=bom)
        text, used = read_text(str(p))
        assert text.startswith("[R] процентиль") and "﻿" not in text
        assert used == ("utf-8-sig" if bom else enc)


def test_nchg_dash_is_parsed_not_skipped():
    rep = parse_A(a_line(chg="-"), "independent", 0)          # CHG_MODE ≠ 3/4: nChg=- раньше терялась строка
    assert rep.point.get("chargers") is None and rep.point.get("speed") == pytest.approx(1.932)


def test_series_by_content_not_filename(new_like):
    a = AnyLogicLogAdapter(new_like)
    kinds = {f["name"]: f["series"] for f in a.files}
    assert kinds == {"base_again.txt": "base", "optquest.txt": "opt", "minimum_point.txt": "check",
                     "sens_final.txt": "sensitivity"}
    enc = {f["name"]: f["encoding"] for f in a.files}
    assert enc["minimum_point.txt"] == "cp1251" and enc["sens_final.txt"] == "utf-8-sig"
    assert a.opt_runs[0].n_range == (5, 5)                      # диапазон N — по содержимому лога
    assert "серия opt" in a.inventory_text() and "итог оптимизатора в логе не напечатан" in a.inventory_text()


def test_classify_rules():
    reps = [parse_A(a_line(v=v), "independent", 0) for v in (1.0, 1.1)]
    assert classify([], [], [], [], []) == "empty"
    assert classify(["x"], [], [], [], reps[:1]) == "smoke"
    assert classify(["x", "y"], [], [], [], reps) == "opt"
    assert classify(["x", "y"], [], [], [], [reps[0], reps[0]]) == "check"


def test_fixed_seed_with_perturbed_points_is_detected():
    a = parse_A(a_line(eps=0.0), "crn", 0)
    b = parse_A(a_line(eps=6e-8), "crn", 1)
    assert reps_differ([[a, b]]) is False


# ------------------------------------------------------------------ итог оптимизатора
def test_opt_best_from_json_cli_and_log_line(new_like):
    spec = "N=5,V=1.39,ACC=1.67,DEACC=2.87,ROT=2.7,J=5.4"
    assert parse_best(spec)[0] == Point.make(5, speed=1.39, accel=1.67, decel=2.87, turn_rate=2.7)
    a = AnyLogicLogAdapter(new_like, parse_opt_best([f"optquest.txt:{spec}"]))
    assert a.opt_runs[0].declared_best.n_agv == 5 and a.opt_runs[0].declared_objective == 5.4
    assert "--opt-best" in a.opt_runs[0].source
    with open(os.path.join(new_like, "opt_best.json"), "w", encoding="utf-8") as f:
        json.dump({"optquest.txt": {"n_agv": 5, "speed": 1.39, "accel": 1.67, "decel": 2.87, "turn_rate": 2.7,
                                    "source": "скриншот OptQuest"}}, f, ensure_ascii=False)
    a = AnyLogicLogAdapter(new_like)
    assert a.opt_runs[0].declared_best is not None and "opt_best.json: скриншот OptQuest" in a.opt_runs[0].source
    with pytest.raises(ValueError):
        AnyLogicLogAdapter(new_like, {"nope.txt": spec})
    with pytest.raises(ValueError):
        parse_opt_best(["без двоеточия"])


def test_best_line_in_log_is_used(tmp_path):
    lines = opt_log_fixed_seed() + ["[BEST] N_AGV=5 nChg=3 V=1.5 ACC=0.5 DEACC=3.0 ROT=2.9 J=5.33"]
    write(tmp_path / "o.txt", lines)
    write(tmp_path / "b.txt", base_log())
    r = AnyLogicLogAdapter(str(tmp_path)).opt_runs[0]
    assert r.declared_best.get("speed") == 1.5 and r.declared_objective == 5.33 and "строка итога" in r.source


# ------------------------------------------------------------------ нормативы
def test_parse_norms():
    assert parse_norms("auto") == ("auto", None) and parse_norms("base") == ("base", None)
    assert parse_norms("P=469,S=285") == ("fixed", {"P": 469.0, "S": 285.0})
    for bad in ("P=469", "X=1,S=2", "P=-1,S=2"):
        with pytest.raises(ValueError):
            parse_norms(bad)


def test_auto_norms_from_runs_when_base_was_rerun_at_fixed_norms(new_like):
    a, opt, plan = make("anylogic-logs", new_like)
    res = run_methodology(a, opt, plan, CFG)
    assert res.norms2["P"] != 469.0                                  # пересчёт по повторной базе — другой
    rec = [e for e in res.trace.entries if e.rule.startswith("2.2* нормативы, действующие")]
    assert rec and "повторная серия базы" in rec[0].inputs and "T95_P = 469 с" in rec[0].verdict
    assert res.solution is not None and res.solution.norms == {"P": 469.0, "S": 285.0}
    assert any(m.startswith("воспроизводимость норматива") for m in res.missing)


def test_strict_base_norms_explain_instead_of_silent_failure(new_like):
    a, opt, plan = make("anylogic-logs", new_like, norms="base")
    res = run_methodology(a, opt, plan, CFG)
    assert res.solution is None
    assert res.missing and res.missing[0].startswith("нормативы:") and "--norms" in res.missing[0]
    assert "РЕШЕНИЕ НЕ НАЙДЕНО" in res.summary()
    a, opt, plan = make("anylogic-logs", new_like, norms="P=469,S=285")
    assert run_methodology(a, opt, plan, CFG).solution is not None


# ------------------------------------------------------------------ план по данным и недостающие данные
def test_new_like_data_decision_and_precise_missing(new_like):
    a, opt, plan = make("anylogic-logs", new_like)
    assert plan.derived and plan.n_range == (5, 5) and plan.base_point.n_agv == 9
    res = run_methodology(a, opt, plan, CFG)
    s = res.solution
    assert s.point.n_agv == 5 and s.point.get("speed") == pytest.approx(1.932)
    assert all(sc.robust for sc in s.sens.values())
    opt_rec = [e for e in res.trace.entries if e.rule.startswith("5.1 корректность запуска")][0]
    assert "репликации одной точки совпадают" in opt_rec.verdict
    miss = " | ".join(res.missing)
    assert "N-1 = 4" in miss and "BestCheck 4 AGV" in miss and "speed=1.8" in miss      # один опыт для 6.5
    assert "перебор speed" in miss                                                      # один опыт для 6.4
    req = {r["param"]: r["requirement"] for r in res.requirements}
    assert req["маршевая скорость V"].startswith("не определено перебором")
    comb = [e for e in res.trace.entries if e.rule.startswith("8.2")][0]
    assert comb.verdict.startswith("ДОПУСТИМО") and "minimum_point.txt" in comb.inputs


def test_extra_data_dir_completes_decision(new_like, old_like):
    """Недостающее (N-1, перебор V) добавляется вторым каталогом --data; база с T95 = 0 — серия назначения."""
    a, opt, plan = make("anylogic-logs", [old_like, new_like])
    res = run_methodology(a, opt, plan, CFG)
    s = res.solution
    assert s.point.n_agv == 5 and s.scans["speed"].requirement == pytest.approx(1.7)
    assert not any("N-1" in m or "перебор" in m for m in res.missing)
    mini = [e for e in res.trace.entries if e.rule.startswith("6.5")][0]
    assert "N = 5 минимально" in mini.verdict
    assert any(e.rule.startswith("2.1 серии базы") for e in res.trace.entries)
    req = {r["param"]: r["requirement"] for r in res.requirements}
    assert req["маршевая скорость V"] == "не менее 1,7"


def test_cli_multiple_data_and_exit_codes(new_like, old_like, tmp_path, capsys):
    out = tmp_path / "out"
    assert main(["run", "--data", new_like, "--data", old_like, "--out", str(out)]) == 0
    text = (out / "trace.txt").read_text(encoding="utf-8")
    assert text.startswith("Опись данных") and "Итог: 5 AGV" in text and (out / "summary.txt").exists()
    assert main(["run", "--data", new_like, "--norms", "base"]) == 3          # решения нет — код 3 и причины
    assert "Причины и недостающие данные" in capsys.readouterr().out


@pytest.mark.skipif(not os.path.isdir(DEMO), reason="нет демонстрационных логов")
def test_derived_plan_reproduces_thesis_decisions_on_demo():
    a, opt, plan = make("anylogic-logs", DEMO, plan_mode="derived")
    res = run_methodology(a, opt, plan, CFG)
    req = {r["param"]: r["requirement"] for r in res.requirements}
    assert res.solution.point.n_agv == 5 and req["маршевая скорость V"] == "не менее 1,7"
    assert "N = 5 минимально" in [e for e in res.trace.entries if e.rule.startswith("6.5")][0].verdict
    # в наборе ВКР нет только совместной проверки минимальных значений (её дают новые логи)
    assert len(res.missing) == 1 and res.missing[0].startswith("совместная проверка минимальных требований")
    _, _, auto = make("anylogic-logs", DEMO)
    assert not auto.derived                     # полный набор ВКР → план ВКР (протокол ВКР не меняется)


def test_api_plan_not_complete_without_solution(new_like):
    fastapi = pytest.importorskip("fastapi")  # noqa: F841
    from fastapi.testclient import TestClient
    from agvmethod.api.app import create_app
    from agvmethod.contract import write_bundle
    c = TestClient(create_app())
    a = AnyLogicLogAdapter(new_like)
    bundle = os.path.join(os.path.dirname(new_like), "bundle")
    only_base = [e for e in a.experiments if e.series == "base"]
    write_bundle(bundle, only_base, [])
    r = c.post("/plan", data={"data_path": bundle}).json()
    assert r["complete"] is False and r["stopped"]
