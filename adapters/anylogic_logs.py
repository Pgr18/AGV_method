"""Адаптер AnyLogic (офлайн): разбор консольных логов модели WH_AGV U15 и сырых времён в контракт.

Строки логов: [A] — итог репликации (уровень A), [R] — итог точки по репликациям (уровень P),
[S] — сводная таблица Sensitivity (уровень S); сырые времена raw_times*.csv — уровень R (база).
Имена параметров модели переводятся в общие: V→speed, ACC→accel, DEACC→decel, ROT→turn_rate, nChg→chargers.
AnyLogic для этого адаптера не нужен.

Назначение лога (серия) определяется по СОДЕРЖИМОМУ, а не по имени файла:
  [R] BasePoint …            → base (база этапа 2);
  [R] BestCheck …            → check (проверочный прогон этапа 6);
  [R] Sens … / таблица [S]   → sensitivity (чувствительность этапа 6);
  [R] N_AGV_Opt / Vscan …    → scan (перебор; при разном nChg в точках перебора — scan-alt);
  только [A], ≥ 2 разных точек → запуск оптимизатора (этап 5);
  только [A], одна точка     → check уровня A (≥ 2 строк) или smoke (1 строка).
Имя файла используется только для подписи и для известных файлов демонстрационного набора ВКР
(KNOWN_OPT: итог OptQuest с экрана эксперимента, который в логе не печатается).
Итог оптимизатора для других файлов: строка лога «best/лучшая … N_AGV=…», файл opt_best.json
в каталоге данных или опция CLI --opt-best.
"""
import csv
import glob
import hashlib
import json
import os
import re
from collections import Counter

from ..contract import (ExperimentResult, Evaluation, FlowResult, OptimizationRun, Point, PointSummary,
                        ReplicationResult, Stat)
from .base import Capabilities, StoreAdapter, StoreOptimizer

NUM = r"(-?[0-9.]+(?:[Ee]-?\d+)?)"
WARMUP_S = 3400.0
# Известные файлы демонстрационного набора ВКР (logs/logs.md): итог OptQuest взят из окна эксперимента
# (скриншоты 04, 05) — во фрагментах логов он не печатается. Для любых других файлов — см. opt_best.json.
KNOWN_OPT = {
    "03_Optimization1_INVALID_no_T95_identical_reps.txt": ("opt1", "Оптимизация №1", None, None),
    "04_Optimization2_4AGV_excerpt.txt": ("opt2", "Оптимизация №2", (4, 6), (
        Point.make(4, speed=1.891, accel=0.538, decel=2.313, turn_rate=1.927), 4.309,
        "screenshots/04_optimization2_best_4AGV.png")),
    "14_Optimization3_N5_excerpt.txt": ("opt3", "Оптимизация №3", (5, 5), (
        Point.make(5, speed=1.932, accel=0.5, decel=3.0, turn_rate=2.854), 5.335,
        "screenshots/05_optimization3_N5_best.png")),
}
OPT_BEST_FILE = "opt_best.json"
# Полный демонстрационный набор ВКР (logs/logs.md): для него по умолчанию используется план ВКР (plans.thesis_plan)
THESIS_FILES = frozenset([
    "01_Simulation_smoke_test.txt", "02_BasePoint_9AGV.txt", "03_Optimization1_INVALID_no_T95_identical_reps.txt",
    "04_Optimization2_4AGV_excerpt.txt", "05_BestCheck_4AGV_INVALID_no_T95_DELTA0.1.txt",
    "06_BestCheck_4AGV_1.9_0.54_2.3_1.93.txt", "07_BestCheck_5AGV_1.9_0.54_2.3_1.93.txt",
    "08_BestCheck_5AGV_1.9_0.5_3.0_2.9.txt", "09_Sensitivity_4AGV_base1.972.txt",
    "10_Sensitivity_5AGV_base1.972.txt", "11_Sensitivity_5AGV_base1.932_final.txt",
    "12_Vscan_5AGV_nChg_auto.txt", "13_Vscan_5AGV_nChg3.txt", "14_Optimization3_N5_excerpt.txt"])
_MODEL_KEYS = {"N": "n_agv", "N_AGV": "n_agv", "V": "speed", "ACC": "accel", "DEACC": "decel", "ROT": "turn_rate",
               "NCHG": "chargers", "J": "objective"}


def _f(pat, s, cast=float):
    m = re.search(pat, s)
    return cast(m.group(1)) if m else None


def _point(s, n=None):
    m = re.search(r"N_AGV=(\d+)(?: nChg=(\S+))? V=" + NUM + " ACC=" + NUM + " DEACC=" + NUM + " ROT=" + NUM, s or "")
    if m is None:
        raise ValueError(f"нет параметров точки (N_AGV, V, ACC, DEACC, ROT) в строке: {(s or '')[:80]!r}")
    chg = m.group(2) if m.group(2) and m.group(2).isdigit() else None   # CHG_MODE ≠ 3/4: nChg=- (не задано)
    return Point.make(int(m.group(1)) if n is None else n, speed=m.group(3), accel=m.group(4),
                      decel=m.group(5), turn_rate=m.group(6), chargers=chg)


def _key(p):
    return (p.n_agv,) + tuple(round(p.get(c), 4) for c in ("speed", "accel", "decel", "turn_rate"))


def read_text(path):
    """Текст файла и кодировка: UTF-8 (с BOM и без), UTF-16 с BOM, иначе cp1251 (консоль Windows)."""
    with open(path, "rb") as fh:
        raw = fh.read()
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw[3:].decode("utf-8", errors="replace"), "utf-8-sig"
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16"), "utf-16"
    try:
        return raw.decode("utf-8"), "utf-8"
    except UnicodeDecodeError:
        return raw.decode("cp1251", errors="replace"), "cp1251"


def parse_A(line, seed_policy, rep):
    """Строка [A] → ReplicationResult (уровень A). Обрезанная/некорректная строка — ValueError."""
    pt = _point(line)
    parts = line.split("TAIL P:")
    if len(parts) != 2 or len(parts[1].split("| S:")) != 2:
        raise ValueError(f"строка [A] без блоков «TAIL P:» и «| S:»: {line[:80]!r}")
    p_part, s_part = parts[1].split("| S:")
    s_part = s_part.split("| REQ")[0]
    flows = {}
    for fl, part, mean_k, bl_k in (("P", p_part, "placeAllMean", "placeBacklog"),
                                   ("S", s_part, "shipAllMean", "shipBacklog")):
        lm = re.search(r"late\(T=" + NUM + r"\)=" + NUM + r" \((\d+)/(\d+)\)", part)
        flows[fl] = FlowResult(
            late_n=int(lm.group(3)) if lm else None, cohort_n=int(lm.group(4)) if lm else None,
            late_norm_s=float(lm.group(1)) if lm else None,
            p95_s=_f(r"p95>?=" + NUM, part), p95_censored="p95>=" in part,
            backlog=_f(bl_k + "=" + NUM, line), offered=_f(r"OFFERED\(window\)=" + NUM, line, lambda x: int(float(x))),
            mean_all_s=_f(mean_k + "=" + NUM, line))
    applied = {"norm_P_s": _f("T95_P=" + NUM, line), "norm_S_s": _f("T95_S=" + NUM, line),
               "late_max": _f("LATE_MAX=" + NUM, line), "delta": _f("DELTA=" + NUM, line)}
    t_end = _f(r"\[A\] t=" + NUM, line)
    if t_end is None:
        raise ValueError(f"строка [A] без момента t=: {line[:80]!r}")
    return ReplicationResult(pt, rep, None, seed_policy, WARMUP_S, t_end, flows,
                             _f(r" util=" + NUM, line), _f("energyPerBox=" + NUM, line), _f(" J2=" + NUM, line),
                             applied, " FEASIBLE (" in line)


_R_NAMES = [("placeAllMean", "mean_all_P"), ("shipAllMean", "mean_all_S"), ("energyPerBox", "energy"),
            ("placeBacklog", "backlog_P"), ("shipBacklog", "backlog_S"), ("J2", "J"), ("загрузка", "util"),
            ("lateP", "late_P"), ("lateS", "late_S"), ("q95P", "p95_P"), ("q95S", "p95_S"),
            ("доля реплик", "frac_ok")]


def parse_log(path, skipped=None, info=None):
    """Файл лога → (список строк [A], блоки [R], строки [S], файловые нормативы).

    Некорректные строки [R]/[S] (обрезанный лог) пропускаются и описываются в списке skipped.
    info (словарь) получает кодировку, подписи блоков [R], строки итога оптимизатора и центр Sensitivity."""
    text, enc = read_text(path)
    lines = text.splitlines()
    A, R, S, last, cur, file_applied = [], [], [], None, None, {}
    labels, best, center = [], [], None
    for no, line in enumerate(lines, start=1):
        try:
            last, cur, file_applied = _parse_line(line, A, R, S, last, cur, file_applied)
            if line.startswith("[R] ") and "reps=" in line and not line.startswith("[R]  "):
                labels.append(line.split()[1])
            if re.match(r"^\W*(best|лучш)", line, re.I) and "N_AGV=" in line:
                best.append(line)
            if line.startswith("[S]") and " база " in line and "N_AGV=" in line:
                m = re.search(r"N_AGV=(\d+) база V=" + NUM + " ACC=" + NUM + " DEACC=" + NUM + " ROT=" + NUM, line)
                if m:
                    center = Point.make(int(m.group(1)), speed=m.group(2), accel=m.group(3), decel=m.group(4),
                                        turn_rate=m.group(5))
        except (ValueError, IndexError) as ex:
            if skipped is not None:
                skipped.append(f"строка {no}: {ex}")
    if info is not None:
        info.update({"encoding": enc, "labels": labels, "best_lines": best, "sens_center": center,
                     "n_R_lines": sum(1 for s in lines if s.startswith("[R]")),
                     "n_lines": len(lines)})
    return A, R, S, file_applied


def _parse_line(line, A, R, S, last, cur, file_applied):
    if line.startswith("[A]"):
        A.append(line)
        last = line
    elif line.startswith("[R] ") and "reps=" in line and not line.startswith("[R]  "):
        pt = _point(line) if " V=" in line else _point(last)
        n = _f(r"reps=(\d+)", line, int)
        cur = {"point": pt, "n": n, "stats": {}, "applied": {}, "max_backlog": None,
               "sens": re.search(r"param=(\w+) step=([-+]?\d+)%", line)}
        R.append(cur)
    elif line.startswith("[R]") and cur is not None:
        m = re.match(r"\[R\]\s+(.+?) = " + NUM + " ± " + NUM, line)
        if m:
            key = next((k for pre, k in _R_NAMES if m.group(1).startswith(pre)), None)
            if key and float(m.group(2)) != -1.0:
                cur["stats"][key] = Stat(float(m.group(2)), float(m.group(3)))
        mb = re.search(r"max placeBacklog = " + NUM + ", max shipBacklog = " + NUM, line)
        if mb:
            cur["max_backlog"] = {"P": float(mb.group(1)), "S": float(mb.group(2))}
        pc = re.search(r"T95_P=" + NUM + " T95_S=" + NUM + " LATE_MAX=" + NUM + r" \| lateP среднее " + NUM +
                       r" \(верх\. " + NUM + r"\) \w+ \| lateS среднее " + NUM + r" \(верх\. " + NUM, line)
        if pc:
            g = [float(x) for x in pc.groups()]
            cur["applied"] = file_applied = {"norm_P_s": g[0], "norm_S_s": g[1], "late_max": g[2]}
            cur["stats"]["late_P"] = Stat(g[3], g[4] - g[3])
            cur["stats"]["late_S"] = Stat(g[5], g[6] - g[5])
        pr = re.search(r"T95_P = " + NUM + r" \(среднее q95P\) или " + NUM + r".*T95_S = " + NUM + " или " + NUM, line)
        if pr:
            cur["proposed"] = (float(pr.group(2)), float(pr.group(4)))
    elif line.startswith("[S] ") and re.match(r"\[S\] \d+ ", line):
        g = line.split()
        # [S] k param step N V ACC DEACC ROT place ship energy fracOK maxPl maxSh maxBlP maxBlS allOK lateP lateS q95P q95S
        S.append({"point": Point.make(int(g[4]), speed=g[5], accel=g[6], decel=g[7], turn_rate=g[8]),
                  "param": g[2], "step": int(g[3].rstrip("%")),
                  "stats": {"mean_all_P": Stat(float(g[9])), "mean_all_S": Stat(float(g[10])),
                            "energy": Stat(float(g[11])), "late_P": Stat(float(g[18])),
                            "late_S": Stat(float(g[19])), "p95_P": Stat(float(g[20])), "p95_S": Stat(float(g[21]))},
                  "frac_ok": float(g[12]), "max_backlog": {"P": float(g[15]), "S": float(g[16])}})
    return last, cur, file_applied


def classify(A, R, S, labels, reps):
    """Серия лога по содержимому: base / check / sensitivity / scan / scan-alt / opt / smoke / empty."""
    if S or "Sens" in labels:
        return "sensitivity"
    if labels:
        lab = Counter(labels).most_common(1)[0][0]
        if lab == "BasePoint":
            return "base"
        if lab == "BestCheck":
            return "check"
        if len({_key(b["point"]) for b in R}) > 1:            # N_AGV_Opt, Vscan и др.: несколько точек
            chg = {r.point.get("chargers") for r in reps}
            return "scan-alt" if len(chg) > 1 else "scan"
        return "check"
    if not reps:
        return "empty" if not A else "smoke"
    if len({_key(r.point) for r in reps}) > 1:
        return "opt"
    return "check" if len(reps) > 1 else "smoke"


def load_raw(path):
    """Сырые времена: список репликаций (по порядку прогонов) {поток: (arr, done)}, t0, t_end, параметры."""
    runs = {}
    text, _ = read_text(path)
    for x in csv.DictReader(text.splitlines(), delimiter=";"):
        r = runs.get(x["run"])
        if r is None:
            r = runs[x["run"]] = {"V": float(x["V"]), "t0": float(x["t_win0"]), "te": float(x["t_end"]),
                                  "P": ([], []), "S": ([], [])}
            if all(k in x and x[k] not in (None, "") for k in ("N_AGV", "ACC", "DEACC", "ROT")):
                r["key"] = (int(float(x["N_AGV"])), round(float(x["V"]), 4), round(float(x["ACC"]), 4),
                            round(float(x["DEACC"]), 4), round(float(x["ROT"]), 4))
        r[x["flow"]][0].append(float(x["arr"]))
        r[x["flow"]][1].append(float(x["done"]) if x["done"] else None)
    return list(runs.values())


def parse_best(spec):
    """«N=5,V=1.932,ACC=0.5,DEACC=3.0,ROT=2.854[,J=5.335]» или словарь → (Point, J)."""
    if isinstance(spec, str):
        d = {}
        for part in re.split(r"[,;]\s*", spec.strip()):
            if not part:
                continue
            k, _, v = part.partition("=")
            d[k.strip()] = v.strip()
    else:
        d = dict(spec)
    kw, obj, n = {}, None, None
    for k, v in d.items():
        name = _MODEL_KEYS.get(k.upper(), k)
        if name == "n_agv":
            n = int(float(v))
        elif name == "objective":
            obj = float(v)
        elif name in ("speed", "accel", "decel", "turn_rate", "chargers"):
            kw[name] = float(v)
        elif name not in ("source", "file"):
            raise ValueError(f"итог оптимизатора: неизвестный параметр {k!r}")
    if n is None or "speed" not in kw:
        raise ValueError(f"итог оптимизатора: нужны N и V (получено {d})")
    return Point.make(n, **kw), obj


def _opt_best_config(data_dir):
    for p in (os.path.join(data_dir, OPT_BEST_FILE), os.path.join(data_dir, "logs", OPT_BEST_FILE)):
        if os.path.exists(p):
            text, _ = read_text(p)
            try:
                return json.loads(text), p
            except json.JSONDecodeError as ex:
                raise ValueError(f"{p}: некорректный JSON ({ex})") from ex
    return {}, None


def _log_files(data_dir):
    d = os.path.join(data_dir, "logs")
    base = d if os.path.isdir(d) else data_dir
    return sorted(glob.glob(os.path.join(base, "*.txt")))


def _raw_files(data_dir):
    out = []
    for pat in ("data/raw_times*.csv", "raw_times*.csv", "logs/raw_times*.csv"):
        out += sorted(glob.glob(os.path.join(data_dir, pat)))
    return out


def load(data_dir, opt_best=None, prefix="", label=None, files_info=None):
    """Каталог данных (logs/*.txt или *.txt, raw_times*.csv) → (эксперименты, запуски оптимизатора).

    opt_best: {имя файла оптимизации: «N=..,V=..,…» или словарь} — итог оптимизатора, если его нет в логе.
    Обрезанные/некорректные строки пропускаются; их число указывается в notes экспериментов
    и в source запусков оптимизатора этого файла. files_info (список) получает описание каждого файла."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"нет каталога данных AnyLogic: {data_dir}")
    paths = _log_files(data_dir)
    if not paths:
        raise FileNotFoundError(f"нет логов AnyLogic (*.txt) в {os.path.join(data_dir, 'logs')} и в {data_dir}")
    file_best, cfg_path = _opt_best_config(data_dir)
    cfg_best = {**file_best, **(opt_best or {})}
    exps, runs = [], []
    raw = [r for p in _raw_files(data_dir) for r in load_raw(p)]
    used_best = set()
    for path in paths:
        fname = os.path.basename(path)
        code, src = fname[:2], (f"{label}/{fname}" if label else fname)
        skipped, info = [], {}
        A, R, S, file_applied = parse_log(path, skipped, info)
        probe = _parse_all_A(A, "independent", [])
        series = classify(A, R, S, info["labels"], probe)
        with open(path, "rb") as fh:
            digest = hashlib.md5(fh.read()).hexdigest()
        fi = {"dir": data_dir, "name": fname, "encoding": info["encoding"], "series": series, "md5": digest,
              "n_A": len(A), "n_R_blocks": len(R), "n_R_lines": info["n_R_lines"], "n_S": len(S),
              "points": _points_summary(probe, R, S), "applied": _applied_summary(probe, file_applied),
              "skipped": list(skipped), "note": "",
              "e0_ref": sorted({float(m) for ln in A for m in re.findall(r"E0_REF=" + NUM, ln)})}
        if files_info is not None:
            files_info.append(fi)
        if series == "opt":
            known = KNOWN_OPT.get(fname)
            evals, prev = [], None
            for rep in _parse_all_A(A, "crn", skipped):   # подряд идущие строки одной точки = одна оценка
                if prev is not None and _key(prev.point) == _key(rep.point):
                    rep.rep = len(evals[-1].reps)
                    evals[-1].reps.append(rep)
                else:
                    evals.append(Evaluation(rep.point, [rep], len(evals)))
                prev = rep
            ns = sorted({e.point.n_agv for e in evals})
            if known:
                rid, lab, nr, best = known
                best_src = best[2] if best else None
            else:
                rid, lab = prefix + "opt:" + os.path.splitext(fname)[0], f"Оптимизация ({src})"
                nr, best, best_src = ((ns[0], ns[-1]) if ns else None), None, None
            spec = cfg_best.get(fname)
            if spec is not None:
                pt, obj = parse_best(spec)
                origin = "--opt-best" if fname in (opt_best or {}) else os.path.basename(cfg_path)
                note = spec.get("source") if isinstance(spec, dict) else None
                best, best_src = (pt, obj, None), origin + (f": {note}" if note else "")
                used_best.add(fname)
            elif not best and info["best_lines"]:
                ln = info["best_lines"][-1]
                best = (_point(ln), _f(r"\bJ2?=" + NUM, ln), None)
                best_src = "строка итога в логе"
            fi["note"] = (f"N {ns[0]}–{ns[-1]}" if ns and ns[0] != ns[-1] else (f"N = {ns[0]}" if ns else "")) + \
                (f"; итог оптимизатора: {best[0].label()} ({best_src})" if best else "; итог оптимизатора в логе не напечатан")
            runs.append(OptimizationRun(rid, lab, evals, nr, best[0] if best else None, best[1] if best else None,
                                        src + (f"; итог: {best_src}" if best else "") + _skipped_note(skipped)))
            continue
        if series == "empty":
            fi["note"] = "нет строк [A]/[R]/[S] — файл пропущен"
            continue
        groups = {}
        for rep in _parse_all_A(A, "independent", skipped):
            groups.setdefault(_key(rep.point), {"reps": [], "R": None, "S": None})["reps"].append(rep)
        for blk in R:
            groups.setdefault(_key(blk["point"]), {"reps": [], "R": None, "S": None})["R"] = blk
        for row in S:
            groups.setdefault(_key(row["point"]), {"reps": [], "R": None, "S": None})["S"] = row
        if series == "base" and raw:
            _attach_raw(groups, raw, fi)
        for k, g in groups.items():
            x = _experiment(f"{prefix}{code}:{len(exps)}", series, g, file_applied, src)
            if skipped:
                x.notes.append(_skipped_note(skipped).lstrip("; "))
            if info["sens_center"] is not None and _key(x.actual_point) == _key(info["sens_center"]):
                x.notes.append("центр серии Sensitivity")
            exps.append(x)
    unused = set(cfg_best) - used_best
    if unused:
        raise ValueError(f"итог оптимизатора задан для файлов, которые не распознаны как запуск оптимизатора: "
                         f"{sorted(unused)}")
    return exps, runs


def _attach_raw(groups, raw, fi):
    """Сырые времена (уровень R) — к репликациям базы с теми же параметрами и тем же числом прогонов."""
    for k, g in groups.items():
        reps = g["reps"]
        if not reps:
            continue
        mine = [r for r in raw if r.get("key") == k] if any("key" in r for r in raw) else \
            [r for r in raw if abs(r["V"] - reps[0].point.get("speed")) < 1e-9]
        if len(mine) != len(reps):
            fi["note"] = f"сырые времена: {len(mine)} прогонов при {len(reps)} строках [A] — не сопоставлены"
            continue
        for rep, rr in zip(reps, mine):
            rep.t_warmup_s, rep.t_end_s = rr["t0"], rr["te"]
            for fl in ("P", "S"):
                rep.flows[fl].arr, rep.flows[fl].done = list(rr[fl][0]), list(rr[fl][1])
        fi["note"] = f"сырые времена сопоставлены: {len(mine)} репликаций (уровень R)"


def _points_summary(reps, R, S):
    pts = []
    for p in [r.point for r in reps] + [b["point"] for b in R] + [s["point"] for s in S]:
        if all(_key(p) != _key(q) for q in pts):
            pts.append(p)
    return pts


def _applied_summary(reps, file_applied):
    vals = {(r.applied.get("norm_P_s"), r.applied.get("norm_S_s"), r.applied.get("late_max")) for r in reps}
    if not vals and file_applied:
        vals = {(file_applied.get("norm_P_s"), file_applied.get("norm_S_s"), file_applied.get("late_max"))}
    return sorted(vals, key=str)


def _parse_all_A(lines, seed_policy, skipped):
    """Строки [A] → репликации; некорректные (обрезанные) строки — в skipped."""
    out = []
    for line in lines:
        try:
            out.append(parse_A(line, seed_policy, 0))
        except (ValueError, IndexError) as ex:
            skipped.append(f"[A]: {ex}")
    return out


def _skipped_note(skipped):
    return f"; пропущено некорректных строк лога: {len(skipped)} ({skipped[0]})" if skipped else ""


def _experiment(exp_id, series, g, file_applied, fname):
    reps, blk, row, notes = g["reps"], g["R"], g["S"], []
    n_full = blk["n"] if blk else 10
    pt = reps[0].point if reps else (blk["point"] if blk else row["point"])
    summary = None
    if blk:
        frac = blk["stats"].pop("frac_ok", None)
        summary = PointSummary("P", blk["n"], blk["stats"], frac.mean if frac else None,
                               blk["applied"].get("late_max"), blk["max_backlog"], blk["applied"])
        if "proposed" in blk:
            notes.append("среда предложила нормативы по сводке [R]: T95_P={:g}, T95_S={:g}".format(*blk["proposed"]))
    elif row:
        summary = PointSummary("S", 10, row["stats"], row["frac_ok"], file_applied.get("late_max"),
                               row["max_backlog"], dict(file_applied))
    if row:
        notes.append(f"Sensitivity: {row['param']} {row['step']:+d} %")
    if reps and len(reps) < n_full:
        notes.append(f"строк [A] {len(reps)} из {n_full} (начало лога обрезано) — используется сводка")
        reps = []
    for i, r in enumerate(reps):
        r.rep = i
    return ExperimentResult(pt, pt, series, "independent", reps, summary, fname, notes, exp_id)


def _labels(dirs):
    names = [os.path.basename(os.path.normpath(d)) or d for d in dirs]
    return [n if names.count(n) == 1 else f"{n}#{i + 1}" for i, n in enumerate(names)]


def inventory_text(files):
    """Опись файлов данных: имя, кодировка, серия (по содержимому), число строк, точки, нормативы в прогонах."""
    out = ["Опись данных (серия определена по содержимому лога):"]
    seen = {}
    for f in files:
        first = seen.setdefault(f.get("md5"), f)
        if first is not f:
            f = dict(f, note=(f["note"] + "; " if f["note"] else "") + f"совпадает побайтно с {first['name']} "
                     "(при повторе точки берётся прогон из каталога, указанного позже)")
        pts = f["points"]
        ptxt = "; ".join(p.label() for p in pts[:2]) + (f"; … всего точек {len(pts)}" if len(pts) > 2 else "")
        ap = ", ".join("T95 " + ("/".join("не задан" if not x or x <= 0 else f"{x:g}" for x in a[:2])) +
                       ("" if a[2] is None else f" r_max {a[2]:g}") for a in f["applied"]) or "—"
        out.append(f"  {f['name']} [{f['encoding']}]: серия {f['series']}; [A] {f['n_A']}, [R] {f['n_R_lines']} "
                   f"(блоков {f['n_R_blocks']}), [S] {f['n_S']}; точки: {ptxt or '—'}; нормативы в прогонах: {ap}"
                   + (f"; {f['note']}" if f["note"] else "")
                   + (f"; пропущено строк: {len(f['skipped'])}" if f["skipped"] else ""))
    return "\n".join(out)


class AnyLogicLogAdapter(StoreAdapter):
    """Офлайн-адаптер AnyLogic: «прогон» = поиск точки в сохранённых логах.

    data_dir — каталог или список каталогов (данные объединяются; при повторах точки берётся
    прогон из каталога, указанного позже). opt_best — {файл оптимизации: итог оптимизатора}."""

    def __init__(self, data_dir, opt_best=None):
        dirs = [data_dir] if isinstance(data_dir, (str, os.PathLike)) else list(data_dir)
        if not dirs:
            raise FileNotFoundError("не указан каталог логов AnyLogic")
        labels = _labels(dirs) if len(dirs) > 1 else [None]
        exps, runs, self.files = [], [], []
        opt_best = dict(opt_best or {})
        for i, (d, lab) in enumerate(zip(dirs, labels)):
            mine = {k: v for k, v in opt_best.items() if os.path.exists(os.path.join(d, "logs", k))
                    or os.path.exists(os.path.join(d, k))}
            e, r = load(d, mine, prefix=f"d{i + 1}/" if i else "", label=lab, files_info=self.files)
            exps += e
            runs += r
            for k in mine:
                opt_best.pop(k)
        if opt_best:
            raise ValueError(f"--opt-best: нет файлов {sorted(opt_best)} в каталогах данных")
        self.data_dirs = dirs
        super().__init__(exps, runs, Capabilities(
            "AnyLogic 8.9 (логи WH_AGV U15)", offline=True, max_model_time_s=18000.0,
            max_opt_iterations=500, max_opt_params=7, data_levels="R (база), A, P, S",
            note="seed в логах не печатается: проверочные прогоны считаются независимыми по описанию экспериментов"))
        self.optimizer = StoreOptimizer(runs)

    def inventory_text(self):
        return inventory_text(self.files)
