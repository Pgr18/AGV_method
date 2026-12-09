"""Параметры правил методики (все в одном объекте; значения по умолчанию — демонстрационные)."""
from dataclasses import asdict, dataclass, fields


@dataclass(frozen=True)
class MethodConfig:
    # --- статистика (этапы 2, 6)
    alpha: float = 0.05            # уровень значимости доверительных интервалов
    # верхняя граница ДИ: True — mean + t(1-α/2)·s/√n (двусторонний 95 %-й ДИ, как в сводках [R] AnyLogic);
    # False — односторонний: mean + t(1-α)·s/√n (так сформулирован критерий этапа 6 в РПЗ)
    ci_two_sided_norm: bool = True     # для норматива (этап 2)
    ci_two_sided_accept: bool = True   # для приёмки по агрегату (этап 6)
    quantile: float = 0.95         # уровень процентиля времени операции
    p95_cut_s: float = 600.0       # когорта для оценки p95: поступившие не позднее t_end - 600 с
    # --- нормативы (этап 2)
    norm_round_s: float = 1.0      # норматив = верх. граница ДИ среднего p95, округлённая до 1 с
    norm_match_tol_s: float = 1.0  # допустимое расхождение норматива этапа 2 и норматива в прогонах
    # --- требования (этапы 2, 5, 6)
    late_max_accept: float = 0.05  # допустимая доля опозданий (по агрегату, этап 6)
    late_max_opt: float = 0.10     # допуск в каждой репликации при оптимизации (этап 5)
    backlog_max: float = 0.05      # допуск баланса потоков δ (в каждой репликации)
    n_reps_check: int = 10         # репликаций в проверочном прогоне (этап 6)
    energy_weight: float = 0.5     # w в J = N + w·e/e0 (этап 5)
    check_point_rtol: float = 0.02  # допустимое отклонение проверенной точки от кандидата (округление)
    # --- чувствительность и требования (этапы 6, 8)
    sens_steps: tuple = (-0.2, -0.1, 0.1, 0.2)
    robust_step: float = 0.10      # устойчивость: требования выполняются при ±10 %
    influence_rel: float = 0.10    # «влияет на KPI»: изменение p95 > 10 % на шагах чувствительности
    margin: float = 0.10           # запас к границе допустимости
    scan_step: float = 0.1         # шаг перебора (округление требования вверх до шага)
    precision_rel: float = 0.05    # условие этапа 3: полуширина ДИ ≤ 5 % величины (справочно)
    monotone_char: str = "speed"   # допущение монотонности для вывода о непроверенных точках N-1

    def to_dict(self):
        """Параметры в виде словаря (для JSON/API); кортежи — списки."""
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in asdict(self).items()}

    @classmethod
    def from_dict(cls, d):
        """Конфигурация по умолчанию с заменой указанных параметров; неизвестное имя или тип — ValueError."""
        known = {f.name: f for f in fields(cls)}
        kw = {}
        for k, v in (d or {}).items():
            if k not in known:
                raise ValueError(f"неизвестный параметр конфигурации: {k}")
            default = known[k].default
            if isinstance(default, tuple):
                v = tuple(float(x) for x in v)
            elif isinstance(default, bool):
                if not isinstance(v, bool):
                    raise ValueError(f"параметр {k}: ожидается true/false")
            elif isinstance(default, int):
                if isinstance(v, bool) or int(v) != v:
                    raise ValueError(f"параметр {k}: ожидается целое число")
                v = int(v)
            elif isinstance(default, float):
                if isinstance(v, bool):
                    raise ValueError(f"параметр {k}: ожидается число")
                v = float(v)
            elif isinstance(default, str):
                v = str(v)
            kw[k] = v
        return cls(**kw)
