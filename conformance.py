"""Условие взаимозаменяемости сред (conformance-тест).

Две среды считаются взаимозаменяемыми для данной модели, если базовый сценарий,
просчитанный в обеих по одной спецификации, даёт статистически эквивалентные
ключевые показатели по репликациям: p95 каждого потока (допуск ±10 % — критерий
адекватности этапа 7) и доли опозданий при общих нормативах (допуск ±0,02).
Эквивалентность проверяется TOST (две односторонние t-проверки Уэлча) при уровне α,
что равносильно попаданию (1-2α)-ДИ разности средних внутрь (-Δ; Δ). Вердикт трёхзначный:
эквивалентно (ДИ внутри допуска), различается (ДИ целиком вне допуска), не определено
(ДИ пересекает границу допуска: репликаций недостаточно; дана оценка нужного их числа).
"""
import math
from dataclasses import dataclass

from scipy.stats import t as _t

from .core.stage2 import late_share, p95
from .core.stats import tost, welch

MARGINS = {"p95_P": ("rel", 0.10), "p95_S": ("rel", 0.10), "late_P": ("abs", 0.02), "late_S": ("abs", 0.02)}


def per_rep(exp, norms, cfg):
    """Показатели по репликациям для сравнения сред."""
    out = {}
    for fl, T in norms.items():
        out[f"p95_{fl}"] = [p95(r, fl, cfg)[0] for r in exp.replications]
        out[f"late_{fl}"] = [late_share(r, fl, T) for r in exp.replications]
    return out


@dataclass
class Row:
    metric: str
    mean_a: float
    mean_b: float
    margin: float
    p_equal: float
    p_tost: float
    ci: tuple
    status: str                    # эквивалентно / различается / не определено
    n_needed: int                  # оценка числа репликаций на среду для мощности 0,8 при d = 0


def conformance(exp_a, exp_b, norms, cfg, margins=MARGINS):
    a, b = per_rep(exp_a, norms, cfg), per_rep(exp_b, norms, cfg)
    rows = []
    for m, (kind, tol) in margins.items():
        xa, xb = a[m], b[m]
        if None in xa or None in xb or len(xa) < 2 or len(xb) < 2:
            raise ValueError(f"conformance: показатель {m} не рассчитан во всех репликациях (нужно ≥ 2 на среду)")
        ma, mb = sum(xa) / len(xa), sum(xb) / len(xb)
        margin = tol * ma if kind == "rel" else tol
        d, p_eq, p_t = tost(xa, xb, margin)
        _, se, df = welch(xa, xb)
        tq = float(_t.ppf(1 - cfg.alpha, df)) if se > 0 else 0.0
        lo, hi = d - tq * se, d + tq * se
        status = "эквивалентно" if -margin < lo and hi < margin else (
            "различается" if lo > margin or hi < -margin else "не определено")
        sp2 = (sum((x - ma) ** 2 for x in xa) / (len(xa) - 1) + sum((x - mb) ** 2 for x in xb) / (len(xb) - 1)) / 2
        n_need = math.ceil(2 * (1.645 + 0.842) ** 2 * sp2 / margin ** 2) if margin > 0 else 0
        rows.append(Row(m, ma, mb, margin, p_eq, p_t, (lo, hi), status, max(n_need, 2)))
    st = {r.status for r in rows}
    verdict = "эквивалентно" if st == {"эквивалентно"} else ("различается" if "различается" in st else "не определено")
    return rows, verdict


VERDICT = {
    "эквивалентно": "среды взаимозаменяемы для этой модели (по базовому сценарию): решения переносятся",
    "различается": "среды НЕ взаимозаменяемы для этой модели: решения одной среды не переносятся на другую, "
                   "методику нужно применить в выбранной среде заново",
    "не определено": "вывод не сделан: репликаций недостаточно для проверки эквивалентности"}


def render(rows, verdict, name_a, name_b, n_a=None, n_b=None):
    out = [f"Conformance: A = {name_a} ({n_a} репл.); B = {name_b} ({n_b} репл.)",
           "| показатель | A, среднее | B, среднее | допуск ± | 90 % ДИ разности | p (Уэлч, равенство) | p (TOST) "
           "| вердикт | нужно репл. на среду |", "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r.metric} | {r.mean_a:.4g} | {r.mean_b:.4g} | {r.margin:.3g} | [{r.ci[0]:.3g}; {r.ci[1]:.3g}] "
                   f"| {r.p_equal:.3g} | {r.p_tost:.3g} | {r.status} | {r.n_needed} |")
    out.append("Вердикт: " + VERDICT[verdict])
    return "\n".join(out)
