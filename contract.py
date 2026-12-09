"""Контракт данных между имитационной моделью и ядром методики, версия 1.0.

Ядро методики принимает только объекты этого модуля; от среды моделирования
требуется выдать их (адаптер) или файлы пакета в том же формате.

Единицы: время — с модельного времени; доли — безразмерные (0..1);
энергия — Вт·ч на размещённую единицу; характеристики AGV — см. CHARACTERISTICS.

Уровни данных (по убыванию полноты; ядро использует наиболее полный из имеющихся):
  R — сырые записи операций (поступление, завершение или None) по каждой репликации;
  A — итоги каждой репликации (число опозданий и размер когорты, p95, backlog, загрузка, энергия);
  P — сводка точки по репликациям: среднее и полуширина ДИ;
  S — сводка точки: только среднее, доля репликаций с выполнением требований и худший backlog.

Пакет файлов (каталог):
  meta.json        — версия, единицы, список экспериментов и запусков оптимизатора;
  replications.csv — уровень A (по строке на репликацию, разделитель «;»);
  records.csv      — уровень R: exp_id; rep; flow; arr_s; done_s (пусто — не завершена).
"""
from __future__ import annotations

import csv
import json
import math
import os
from dataclasses import dataclass, field, asdict

CONTRACT_NAME, CONTRACT_VERSION = "agvmethod-contract", "1.0"
CHARACTERISTICS = {"speed": "м/с", "accel": "м/с²", "decel": "м/с²", "turn_rate": "рад/с", "chargers": "шт."}
CHAR_RU = {"speed": "маршевая скорость V", "accel": "ускорение a", "decel": "торможение d",
           "turn_rate": "угловая скорость поворота ω", "chargers": "число зарядных станций"}
FLOWS = {"P": "размещение", "S": "отгрузка"}
SEED_POLICIES = ("independent", "crn", "unknown")


class NotAvailable(Exception):
    """Среда не может выдать результаты для запрошенной точки (например, их нет в логах).

    Определено в контракте, чтобы драйвер алгоритма не зависел от пакета адаптеров."""


class ContractError(ValueError):
    """Пакет файлов не соответствует контракту данных (с указанием файла и строки)."""


@dataclass(frozen=True)
class Point:
    """Точка пространства решений: число AGV и характеристики (общие имена, не имена модели)."""
    n_agv: int
    chars: tuple = ()  # отсортированные пары (имя, значение)

    @classmethod
    def make(cls, n_agv, **chars):
        return cls(int(n_agv), tuple(sorted((k, float(v)) for k, v in chars.items() if v is not None)))

    def get(self, name, default=None):
        return dict(self.chars).get(name, default)

    def replace(self, n_agv=None, **chars):
        d = dict(self.chars)
        d.update(chars)
        return Point.make(self.n_agv if n_agv is None else n_agv, **d)

    def drop(self, *names):
        return Point.make(self.n_agv, **{k: v for k, v in self.chars if k not in names})

    def max_rel_dev(self, other):
        """Наибольшее относительное отклонение характеристик other от self (по ключам self)."""
        if other.n_agv != self.n_agv:
            return math.inf
        dev = 0.0
        for k, v in self.chars:
            w = other.get(k)
            if w is None:
                continue
            dev = max(dev, abs(w - v) / max(abs(v), 1e-12))
        return dev

    def label(self):
        c = " / ".join(f"{k}={v:.4g}" for k, v in self.chars)
        return f"N={self.n_agv} [{c}]"

    def to_dict(self):
        return {"n_agv": self.n_agv, "chars": dict(self.chars)}

    @classmethod
    def from_dict(cls, d):
        try:
            n, chars = d["n_agv"], d.get("chars", {})
        except (KeyError, TypeError, AttributeError) as ex:
            raise ContractError(f"точка {d!r}: нужны поля n_agv и chars") from ex
        unknown = set(chars) - set(CHARACTERISTICS)
        if unknown:
            raise ContractError(f"точка {d!r}: неизвестные характеристики {sorted(unknown)}")
        return cls.make(n, **chars)


@dataclass
class FlowResult:
    """Итоги одного потока в одной репликации."""
    arr: list | None = None        # R: моменты поступления операций окна, с
    done: list | None = None       # R: моменты завершения, с (None — не завершена к t_end)
    late_n: int | None = None      # A: число опоздавших в когорте (рассчитано средой)
    cohort_n: int | None = None    # A: размер когорты
    late_norm_s: float | None = None  # норматив, при котором среда считала late_n, с
    p95_s: float | None = None     # A: оценка p95 по когорте [t0; t_end - 600 с], с
    p95_censored: bool = False     # True — оценка является нижней границей
    backlog: float | None = None   # доля необслуженного потока (прирост незавершённых / поступившие)
    offered: int | None = None     # число поступивших в окне
    mean_all_s: float | None = None  # среднее время с учётом незавершённых (справочно), с


@dataclass
class ReplicationResult:
    point: Point
    rep: int
    seed: int | None
    seed_policy: str               # independent | crn | unknown
    t_warmup_s: float
    t_end_s: float
    flows: dict                    # {"P": FlowResult, "S": FlowResult}
    util: float | None = None      # загрузка парка, доля
    energy_wh_per_unit: float | None = None
    objective: float | None = None  # J, если его считала среда (оптимизатор)
    applied: dict = field(default_factory=dict)  # параметры, применённые в среде (norm_P_s, norm_S_s, late_max, delta)
    sim_feasible: bool | None = None  # собственный вердикт среды (только для сверки)

    def fingerprint(self):
        """Отпечаток результатов: совпадение отпечатков = одинаковые репликации."""
        vals = [self.util, self.energy_wh_per_unit]
        for f in sorted(self.flows):
            fr = self.flows[f]
            vals += [fr.p95_s, fr.backlog, fr.mean_all_s, fr.late_n,
                     None if fr.done is None else tuple(fr.done)]
        # 6 значащих цифр: OptQuest возмущает параметры на ~1e-8 — при фиксированном seed результаты
        # таких «разных» точек совпадают до 1e-7 и должны считаться совпадающими
        return tuple(float(f"{v:.6g}") if isinstance(v, float) else v for v in vals)


@dataclass
class Stat:
    mean: float
    hw: float | None = None        # полуширина двустороннего 95 %-го ДИ, как её посчитала среда (уровень P)


@dataclass
class PointSummary:
    level: str                     # "P" или "S"
    n_reps: int
    stats: dict                    # имена: late_P, late_S, p95_P, p95_S, backlog_P, ...
    frac_ok: float | None = None   # доля репликаций, где среда сочла требования выполненными
    late_max_applied: float | None = None  # допуск, с которым среда считала frac_ok
    max_backlog: dict | None = None  # {"P": .., "S": ..} — худшая репликация
    applied: dict = field(default_factory=dict)  # нормативы, при которых среда считала доли опозданий


@dataclass
class ExperimentResult:
    point: Point                   # запрошенная точка
    actual_point: Point            # фактически просчитанная точка
    series: str
    seed_policy: str
    replications: list = field(default_factory=list)
    summary: PointSummary | None = None
    source: str = ""
    notes: list = field(default_factory=list)
    exp_id: str = ""

    @property
    def level(self):
        if self.replications:
            return "R" if all(r.flows["P"].arr is not None for r in self.replications) else "A"
        return self.summary.level if self.summary else "-"


@dataclass
class Evaluation:
    point: Point
    reps: list                     # ReplicationResult
    iteration: int


@dataclass
class OptimizationRun:
    run_id: str
    label: str
    evaluations: list
    n_range: tuple | None = None
    declared_best: Point | None = None   # итог, выданный самим оптимизатором
    declared_objective: float | None = None
    source: str = ""


# ---------------------------------------------------------------- JSON Schema (meta.json)
def json_schema():
    point = {"type": "object", "required": ["n_agv", "chars"],
             "properties": {"n_agv": {"type": "integer", "minimum": 1},
                            "chars": {"type": "object", "additionalProperties": {"type": "number"},
                                      "propertyNames": {"enum": list(CHARACTERISTICS)}}}}
    stat = {"type": "object", "required": ["mean"], "properties": {"mean": {"type": "number"},
                                                                   "hw": {"type": ["number", "null"]}}}
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": f"{CONTRACT_NAME} {CONTRACT_VERSION}: meta.json",
        "type": "object", "required": ["contract", "version", "experiments"],
        "properties": {
            "contract": {"const": CONTRACT_NAME}, "version": {"const": CONTRACT_VERSION},
            "units": {"type": "object"},
            "experiments": {"type": "array", "items": {
                "type": "object", "required": ["exp_id", "series", "seed_policy", "point", "actual_point"],
                "properties": {
                    "exp_id": {"type": "string"}, "series": {"type": "string"},
                    "seed_policy": {"enum": list(SEED_POLICIES)}, "source": {"type": "string"},
                    "point": point, "actual_point": point, "notes": {"type": "array", "items": {"type": "string"}},
                    "summary": {"type": ["object", "null"], "properties": {
                        "level": {"enum": ["P", "S"]}, "n_reps": {"type": "integer"},
                        "stats": {"type": "object", "additionalProperties": stat},
                        "frac_ok": {"type": ["number", "null"]}, "late_max_applied": {"type": ["number", "null"]},
                        "max_backlog": {"type": ["object", "null"]}, "applied": {"type": "object"}}}}}},
            "optimization_runs": {"type": "array", "items": {
                "type": "object", "required": ["run_id", "evaluations"],
                "properties": {"run_id": {"type": "string"}, "label": {"type": "string"},
                               "n_range": {"type": ["array", "null"]}, "source": {"type": "string"},
                               "declared_best": {"oneOf": [point, {"type": "null"}]},
                               "declared_objective": {"type": ["number", "null"]},
                               "evaluations": {"type": "array", "items": {
                                   "type": "object", "required": ["exp_id", "iteration"]}}}}},
        }}


# ---------------------------------------------------------------- запись / чтение пакета файлов
_REP_COLS = ["exp_id", "rep", "seed", "seed_policy", "n_agv", *CHARACTERISTICS, "t_warmup_s", "t_end_s",
             "util", "energy_wh_per_unit", "objective", "sim_feasible", "applied_json"]
_FLOW_COLS = ["late_n", "cohort_n", "late_norm_s", "p95_s", "p95_censored", "backlog", "offered", "mean_all_s"]


def _s(v):
    return "" if v is None else (repr(v) if isinstance(v, float) else str(v))


def _f(s, cast=float):
    return None if s == "" else cast(s)


def write_bundle(path, experiments, opt_runs=()):
    """Сохраняет эксперименты и запуски оптимизатора в пакет файлов контракта."""
    os.makedirs(path, exist_ok=True)
    exps, runs = [], []
    allexp = list(experiments)
    for run in opt_runs:
        ev = []
        for e in run.evaluations:
            x = ExperimentResult(e.point, e.point, "opt:" + run.run_id,
                                 e.reps[0].seed_policy if e.reps else "unknown", e.reps,
                                 exp_id=f"{run.run_id}#{e.iteration}", source=run.source)
            allexp.append(x)
            ev.append({"exp_id": x.exp_id, "iteration": e.iteration})
        runs.append({"run_id": run.run_id, "label": run.label, "n_range": run.n_range, "source": run.source,
                     "declared_best": run.declared_best.to_dict() if run.declared_best else None,
                     "declared_objective": run.declared_objective, "evaluations": ev})
    with open(os.path.join(path, "replications.csv"), "w", newline="", encoding="utf-8") as fr, \
            open(os.path.join(path, "records.csv"), "w", newline="", encoding="utf-8") as fc:
        wr, wc = csv.writer(fr, delimiter=";"), csv.writer(fc, delimiter=";")
        wr.writerow(_REP_COLS + [f"{fl}_{c}" for fl in FLOWS for c in _FLOW_COLS])
        wc.writerow(["exp_id", "rep", "flow", "arr_s", "done_s"])
        for x in allexp:
            for r in x.replications:
                row = [x.exp_id, r.rep, _s(r.seed), r.seed_policy, r.point.n_agv,
                       *[_s(r.point.get(c)) for c in CHARACTERISTICS], _s(r.t_warmup_s), _s(r.t_end_s),
                       _s(r.util), _s(r.energy_wh_per_unit), _s(r.objective), _s(r.sim_feasible),
                       json.dumps(r.applied, sort_keys=True)]
                for fl in FLOWS:
                    f = r.flows[fl]
                    row += [_s(getattr(f, c)) for c in _FLOW_COLS]
                    if f.arr is not None:
                        for a, d in zip(f.arr, f.done):
                            wc.writerow([x.exp_id, r.rep, fl, _s(a), _s(d)])
                wr.writerow(row)
            if x.series.startswith("opt:"):
                continue
            exps.append({"exp_id": x.exp_id, "series": x.series, "seed_policy": x.seed_policy, "source": x.source,
                         "point": x.point.to_dict(), "actual_point": x.actual_point.to_dict(), "notes": x.notes,
                         "summary": None if x.summary is None else {
                             **asdict(x.summary), "stats": {k: asdict(v) for k, v in x.summary.stats.items()}}})
    meta = {"contract": CONTRACT_NAME, "version": CONTRACT_VERSION,
            "units": {"time": "с", "share": "доля 0..1", "energy": "Вт·ч/ед.", **CHARACTERISTICS},
            "experiments": exps, "optimization_runs": runs}
    with open(os.path.join(path, "meta.json"), "w", encoding="utf-8") as fm:
        json.dump(meta, fm, ensure_ascii=False, indent=1)


def _need(d, key, where):
    if key not in d:
        raise ContractError(f"{where}: нет обязательного поля «{key}»")
    return d[key]


def read_bundle(path):
    """Читает пакет файлов: (эксперименты, запуски оптимизатора). Проверяет версию контракта,
    обязательные поля (необязательные по схеме поля — со значениями по умолчанию) и ссылочную
    целостность; ошибки формата — ContractError с указанием файла и строки."""
    mp = os.path.join(path, "meta.json")
    try:
        with open(mp, encoding="utf-8") as fm:
            meta = json.load(fm)
    except json.JSONDecodeError as ex:
        raise ContractError(f"{mp}: некорректный JSON ({ex})") from ex
    if meta.get("contract") != CONTRACT_NAME or meta.get("version") != CONTRACT_VERSION:
        raise ContractError(f"неподдерживаемый контракт: {meta.get('contract')} {meta.get('version')} "
                            f"(ожидается {CONTRACT_NAME} {CONTRACT_VERSION})")
    recs = {}
    rp = os.path.join(path, "records.csv")
    if os.path.exists(rp):                       # уровень R необязателен
        with open(rp, encoding="utf-8") as fc:
            for i, row in enumerate(csv.DictReader(fc, delimiter=";"), start=2):
                try:
                    a, d = recs.setdefault((row["exp_id"], int(row["rep"]), row["flow"]), ([], []))
                    arr, done = float(row["arr_s"]), _f(row["done_s"])
                except (KeyError, TypeError, ValueError) as ex:
                    raise ContractError(f"{rp}, строка {i}: {ex!r}") from ex
                if done is not None and done < arr:
                    raise ContractError(f"{rp}, строка {i}: завершение {done} раньше поступления {arr}")
                a.append(arr)
                d.append(done)
    reps = {}
    fp = os.path.join(path, "replications.csv")
    with open(fp, encoding="utf-8") as fr:
        for i, row in enumerate(csv.DictReader(fr, delimiter=";"), start=2):
            try:
                pt = Point.make(int(row["n_agv"]), **{c: _f(row[c]) for c in CHARACTERISTICS})
                flows = {}
                for fl in FLOWS:
                    g = {c: row[f"{fl}_{c}"] for c in _FLOW_COLS}
                    arr, done = recs.get((row["exp_id"], int(row["rep"]), fl), (None, None))
                    flows[fl] = FlowResult(arr, done, _f(g["late_n"], int), _f(g["cohort_n"], int),
                                           _f(g["late_norm_s"]), _f(g["p95_s"]), g["p95_censored"] == "True",
                                           _f(g["backlog"]), _f(g["offered"], int), _f(g["mean_all_s"]))
                if row["seed_policy"] not in SEED_POLICIES:
                    raise ValueError(f"seed_policy={row['seed_policy']!r} не из {SEED_POLICIES}")
                sf = row["sim_feasible"]
                reps.setdefault(row["exp_id"], []).append(ReplicationResult(
                    pt, int(row["rep"]), _f(row["seed"], int), row["seed_policy"], float(row["t_warmup_s"]),
                    float(row["t_end_s"]), flows, _f(row["util"]), _f(row["energy_wh_per_unit"]),
                    _f(row["objective"]), json.loads(row["applied_json"] or "{}"), None if sf == "" else sf == "True"))
            except (KeyError, TypeError, ValueError) as ex:
                raise ContractError(f"{fp}, строка {i}: {ex!r}") from ex
    exps = []
    for j, e in enumerate(_need(meta, "experiments", "meta.json")):
        where = f"meta.json: experiments[{j}]"
        sm = e.get("summary")
        try:
            summ = None if sm is None else PointSummary(
                _need(sm, "level", where), _need(sm, "n_reps", where),
                {k: Stat(**v) for k, v in sm.get("stats", {}).items()}, sm.get("frac_ok"),
                sm.get("late_max_applied"), sm.get("max_backlog"), sm.get("applied", {}))
        except TypeError as ex:
            raise ContractError(f"{where}.summary: {ex}") from ex
        if summ is not None and summ.level not in ("P", "S"):
            raise ContractError(f"{where}.summary: уровень {summ.level!r} не из P, S")
        eid = _need(e, "exp_id", where)
        if _need(e, "seed_policy", where) not in SEED_POLICIES:
            raise ContractError(f"{where}: seed_policy={e['seed_policy']!r} не из {SEED_POLICIES}")
        exps.append(ExperimentResult(Point.from_dict(_need(e, "point", where)),
                                     Point.from_dict(_need(e, "actual_point", where)), _need(e, "series", where),
                                     e["seed_policy"], reps.get(eid, []), summ, e.get("source", ""),
                                     list(e.get("notes", [])), eid))
    runs = []
    for j, r in enumerate(meta.get("optimization_runs", [])):
        where = f"meta.json: optimization_runs[{j}]"
        ev = []
        for x in _need(r, "evaluations", where):
            xr = reps.get(_need(x, "exp_id", where))
            if not xr:
                raise ContractError(f"{where}: оценка {x['exp_id']!r} без репликаций в replications.csv")
            ev.append(Evaluation(xr[0].point, xr, _need(x, "iteration", where)))
        db, nr = r.get("declared_best"), r.get("n_range")
        rid = _need(r, "run_id", where)
        runs.append(OptimizationRun(rid, r.get("label", rid), ev, tuple(nr) if nr else None,
                                    Point.from_dict(db) if db else None, r.get("declared_objective"),
                                    r.get("source", "")))
    return exps, runs
