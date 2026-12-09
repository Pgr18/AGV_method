"""Статистические функции ядра (без зависимостей от среды моделирования)."""
import math
from scipy.stats import t as _t


def t_quantile(n, alpha, two_sided):
    """Квантиль Стьюдента для границы ДИ по n репликациям."""
    return float(_t.ppf(1 - alpha / (2 if two_sided else 1), n - 1))


def mean_ci(xs, alpha=0.05, two_sided=True):
    """(среднее, полуширина ДИ, верхняя граница) по значениям репликаций."""
    n = len(xs)
    if n == 0 or any(x is None for x in xs):
        raise ValueError(f"нужны значения всех репликаций, получено: {list(xs)}")
    m = sum(xs) / n
    if n < 2:
        return m, math.inf, math.inf
    s = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    hw = t_quantile(n, alpha, two_sided) * s / math.sqrt(n)
    return m, hw, m + hw


def round_half_up(x, step=1.0):
    """Округление к ближайшему кратному step, половина — вверх (round() Python округляет к чётному)."""
    return math.floor(x / step + 0.5) * step


def upper_bound_from_mean(m, n, cap, alpha=0.05, two_sided=True):
    """Верхняя граница ДИ доли при известных только среднем m и границе значений [0; cap].

    Худший случай дисперсии: s² ≤ n·m·(cap - m)/(n - 1) ⇒ hw ≤ t·√(m·(cap - m)/(n - 1)).
    Используется для сводок уровня S (без полуширины)."""
    if m <= 0:
        return 0.0
    return m + t_quantile(n, alpha, two_sided) * math.sqrt(max(m * (cap - m), 0.0) / (n - 1))


def welch(a, b):
    """Разность средних, её стандартная ошибка и число степеней свободы (Уэлч)."""
    na, nb = len(a), len(b)
    ma, mb = sum(a) / na, sum(b) / nb
    va = sum((x - ma) ** 2 for x in a) / (na - 1)
    vb = sum((x - mb) ** 2 for x in b) / (nb - 1)
    se2 = va / na + vb / nb
    if se2 == 0:
        return ma - mb, 0.0, na + nb - 2
    df = se2 ** 2 / ((va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1)) if va + vb > 0 else na + nb - 2
    return ma - mb, math.sqrt(se2), df


def tost(a, b, margin):
    """Проверка эквивалентности двух выборок (две односторонние t-проверки Уэлча).

    Возвращает (разность, p_равенства, p_эквивалентности); эквивалентность при p_экв < α."""
    d, se, df = welch(a, b)
    if se == 0:
        return d, (1.0 if d == 0 else 0.0), (0.0 if abs(d) < margin else 1.0)
    p_eq = 2 * (1 - _t.cdf(abs(d) / se, df))
    p_lo = 1 - _t.cdf((d + margin) / se, df)
    p_hi = _t.cdf((d - margin) / se, df)
    return d, float(p_eq), float(max(p_lo, p_hi))
