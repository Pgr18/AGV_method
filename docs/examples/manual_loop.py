"""Пример ручного цикла «план → прогоны → пакет → повтор» со своим планом экспериментов.

Роль пользователя, который выполняет прогоны в своей среде вручную, здесь играет игрушечная
модель из my_adapter.py; в реальной работе шаги 2–3 выполняются в среде моделирования,
а результаты выгружаются в пакет контракта.

Запуск из каталога, содержащего пакет agvmethod:
    python agvmethod/docs/examples/manual_loop.py [каталог_пакета]
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from my_adapter import MY_PLAN, RANGES, MySimulatorAdapter  # noqa: E402

from agvmethod.adapters.contract_files import ManualAdapter  # noqa: E402
from agvmethod.config import MethodConfig  # noqa: E402
from agvmethod.contract import NotAvailable, read_bundle, write_bundle  # noqa: E402
from agvmethod.core import stage8  # noqa: E402
from agvmethod.core.stage2 import energy_ref  # noqa: E402
from agvmethod.optimizers import RandomSearchOptimizer  # noqa: E402
from agvmethod.pipeline import run_methodology  # noqa: E402

cfg = MethodConfig()
bundle = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp(prefix="manual_bundle_")
os.makedirs(bundle, exist_ok=True)
sim = MySimulatorAdapter(master_seed=1)          # «среда моделирования пользователя»

for step in range(1, 11):
    # 1. Алгоритм по текущему пакету: остановка (нет базы) или проход с записью недостающих прогонов в план
    m = ManualAdapter(bundle)
    try:
        res = run_methodology(m, m.optimizer, MY_PLAN, cfg)
    except NotAvailable:
        res = None
    m.write_plan(os.path.join(bundle, "plan.csv"))
    print(f"шаг {step}: экспериментов в пакете {len(m.experiments)}, запусков оптимизатора {len(m.opt_runs)}, "
          f"прогонов в плане {len(m.requests)}, решение: "
          + ("—" if res is None or res.solution is None else res.solution.point.label()))
    if res is not None and res.solution is not None and not m.requests:
        break
    # 2. Пользователь выполняет прогоны плана в своей среде
    exps, runs = (read_bundle(bundle) if os.path.exists(os.path.join(bundle, "meta.json")) else ([], []))
    for series, point, n_reps, seed_policy in m.requests:
        e = sim.run(point, n_reps, seed_policy, series)
        e.exp_id = f"{series}-{len(exps)}"
        exps.append(e)
    # 3. Оптимизатор в ручном режиме не планируется: его запуски пользователь добавляет сам
    #    (диапазон N и каждое фиксированное N, к которому может перейти правило N + 1)
    if res is not None and not runs:
        for lo, hi in [MY_PLAN.n_range] + [(n, n) for n in range(MY_PLAN.n_range[0], MY_PLAN.base_point.n_agv + 1)]:
            e0 = energy_ref(next(e for e in exps if e.series == "base").replications)
            runs += RandomSearchOptimizer(sim, RANGES, n_points=15, n_reps=5).optimize(res.norms2, cfg, e0, (lo, hi))
    write_bundle(bundle, exps, runs)

print(stage8.to_markdown(res.requirements) if res and res.solution else "решение не получено")
