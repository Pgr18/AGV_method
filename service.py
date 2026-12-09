"""Прикладной слой: выбор адаптера по имени и сценарии, общие для CLI и API (правила методики не меняет)."""
import os

from .adapters.anylogic_logs import THESIS_FILES, AnyLogicLogAdapter, parse_best
from .adapters.contract_files import ContractFileAdapter, ManualAdapter
from .adapters.reference import ReferenceDESAdapter
from .conformance import conformance
from .optimizers import RandomSearchOptimizer
from .plans import RANGES, derive_plan, reference_plan, thesis_plan

DEFAULT_DATA = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "p95", "WH_AGV_p95_context")
ADAPTERS = ("anylogic-logs", "contract", "manual", "reference")
CONFORMANCE_NORMS = {"P": 469.0, "S": 285.0}   # общие нормативы спецификации conformance-теста


PLAN_MODES = ("auto", "thesis", "derived")


def parse_norms(text):
    """--norms: auto | base | «P=469,S=285» → (policy, dict | None)."""
    if text in (None, "", "auto"):
        return "auto", None
    if text == "base":
        return "base", None
    d = {}
    for part in text.replace(";", ",").split(","):
        k, _, v = part.partition("=")
        k = k.strip().upper().replace("T95_", "")
        if k not in ("P", "S") or not v.strip():
            raise ValueError(f"--norms: ожидается auto, base или P=<с>,S=<с> (получено {text!r})")
        d[k] = float(v)
    if set(d) != {"P", "S"} or min(d.values()) <= 0:
        raise ValueError(f"--norms: нужны оба положительных норматива P и S (получено {text!r})")
    return "fixed", d


def parse_opt_best(items):
    """--opt-best «ФАЙЛ:N=5,V=1.932,ACC=0.5,DEACC=3.0,ROT=2.854[,J=5.335]» (можно несколько)."""
    out = {}
    for it in items or []:
        fname, sep, spec = it.partition(":")
        if not sep or not fname.strip():
            raise ValueError(f"--opt-best: ожидается ФАЙЛ:N=..,V=..,ACC=..,DEACC=..,ROT=.. (получено {it!r})")
        parse_best(spec)                     # проверка формата сразу
        out[fname.strip()] = spec
    return out


def _dirs(data):
    if data is None:
        return []
    return [data] if isinstance(data, (str, os.PathLike)) else [d for d in data if d]


def make(adapter, data, seed=2026, n_points=30, plan_mode="auto", norms=None, opt_best=None):
    """(адаптер, оптимизатор, план) по имени адаптера.

    data — каталог или список каталогов (anylogic-logs объединяет данные нескольких каталогов).
    plan_mode: auto — план ВКР для полного демонстрационного набора, иначе план по данным; thesis; derived.
    norms: строка --norms (auto | base | P=..,S=..). opt_best: {файл оптимизации: итог оптимизатора}."""
    if plan_mode not in PLAN_MODES:
        raise ValueError(f"план: {' | '.join(PLAN_MODES)} (получено {plan_mode!r})")
    policy, fixed = parse_norms(norms)
    dirs = _dirs(data)
    if adapter == "anylogic-logs":
        a = AnyLogicLogAdapter(dirs or DEFAULT_DATA, opt_best)
        names = {f["name"] for f in a.files}
        thesis = plan_mode == "thesis" or (plan_mode == "auto" and len(a.data_dirs) == 1 and THESIS_FILES <= names)
        return a, a.optimizer, _with_norms(thesis_plan() if thesis else derive_plan(a), policy, fixed)
    if len(dirs) > 1:
        raise ValueError(f"адаптер {adapter}: несколько каталогов --data поддерживает только anylogic-logs")
    data = dirs[0] if dirs else None
    if adapter in ("contract", "manual") and not data:
        raise ValueError(f"адаптер {adapter}: укажите каталог пакета контракта (--data)")
    if adapter == "contract":
        a = ContractFileAdapter(data)
        return a, a.optimizer, _with_norms(derive_plan(a) if plan_mode == "derived" else thesis_plan(), policy, fixed)
    if adapter == "manual":
        a = ManualAdapter(data)
        return a, a.optimizer, _with_norms(thesis_plan(), policy, fixed)
    if adapter == "reference":
        a = ReferenceDESAdapter(master_seed=seed)
        return a, RandomSearchOptimizer(a, RANGES, n_points=n_points), reference_plan()
    raise ValueError(f"неизвестный адаптер: {adapter}")


def _with_norms(plan, policy, fixed):
    plan.norms_policy = "base" if policy == "base" else "auto"
    plan.norms = fixed
    return plan


def conformance_series(cfg, data=None, seed=2026, reps=50, base_a=None, name_a="AnyLogic (логи, база 9 AGV)"):
    """Серии conformance-теста, как в CLI: среда A против эталонной ДСМ (10 и reps репликаций)
    и положительный контроль (две серии эталонной ДСМ). Возвращает [(rows, verdict, name_a, name_b, n_a, n_b)]."""
    plan = thesis_plan()
    if base_a is None:
        base_a = AnyLogicLogAdapter(data or DEFAULT_DATA).run(plan.base_point, cfg.n_reps_check, "independent",
                                                             series="base")
    ref = ReferenceDESAdapter(master_seed=seed)
    out = []
    for n_ref in (10, reps):
        base_b = ref.run(plan.base_point, n_ref, "independent", series="base")
        out.append((*conformance(base_a, base_b, CONFORMANCE_NORMS, cfg), name_a, "эталонная ДСМ",
                    len(base_a.replications), n_ref))
    for n_ref in (10, reps):
        b1 = ref.run(plan.base_point, n_ref, "independent", series="base")
        b2 = ref.run(plan.base_point, n_ref, "independent", series="base")
        out.append((*conformance(b1, b2, CONFORMANCE_NORMS, cfg), "эталонная ДСМ, серия 1",
                    "эталонная ДСМ, серия 2 (положительный контроль)", n_ref, n_ref))
    return out
