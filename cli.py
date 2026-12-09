"""Командная строка: python -m agvmethod {run, export, conformance, schema, serve}."""
import argparse
import json
import os
import sys

from .adapters.base import NotAvailable
from .adapters.contract_files import ManualAdapter
from . import __version__
from .config import MethodConfig
from .conformance import render
from .contract import CONTRACT_VERSION, ContractError, json_schema, write_bundle
from .core import stage8
from .pipeline import run_methodology
from .service import (CONFORMANCE_NORMS, DEFAULT_DATA, conformance_series, make,  # noqa: F401 (make, DEFAULT_DATA — реэкспорт)
                      parse_opt_best)

def report(res):
    out = [res.trace.render(), "", "Таблица требований (этап 8):", stage8.to_markdown(res.requirements)]
    return "\n".join(out)


def _write(path, text):
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def main(argv=None):
    """Точка входа CLI. Код возврата: 0 — успех, 2 — ошибка данных или алгоритм остановлен,
    3 — методика выполнена, но решение не найдено (причины — в конце вывода)."""
    try:
        return _main(argv)
    except (NotAvailable, ContractError, FileNotFoundError, ValueError) as ex:
        print(f"agvmethod: ошибка: {ex}", file=sys.stderr)
        return 2


def _main(argv=None):
    ap = argparse.ArgumentParser(prog="agvmethod", description="Методика определения характеристик AGV")
    ap.add_argument("--version", action="version", version=f"agvmethod {__version__} (контракт {CONTRACT_VERSION})")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="выполнить алгоритм 1 и напечатать протокол решений")
    r.add_argument("--adapter", default="anylogic-logs", choices=["anylogic-logs", "contract", "manual", "reference"])
    r.add_argument("--data", action="append", default=None,
                   help="каталог данных (логи AnyLogic: logs/*.txt или *.txt; пакет контракта). "
                        "anylogic-logs: можно указать несколько раз — данные объединяются")
    r.add_argument("--norms", default="auto",
                   help="нормативы T95: auto (по умолчанию) | base (строго этап 2 по базе) | P=469,S=285 (заданы)")
    r.add_argument("--opt-best", action="append", default=None, metavar="ФАЙЛ:N=..,V=..,ACC=..,DEACC=..,ROT=..[,J=..]",
                   help="итог оптимизатора для лога оптимизации, если он не напечатан в логе (можно несколько)")
    r.add_argument("--plan", default="auto", choices=["auto", "thesis", "derived"],
                   help="план экспериментов: auto — план ВКР для полного демонстрационного набора, иначе по данным")
    r.add_argument("--out", default=None, help="каталог для trace.txt и requirements.{csv,md}")
    r.add_argument("--plan-out", default=None, help="ручной режим: куда записать план недостающих прогонов")
    r.add_argument("--seed", type=int, default=2026)
    e = sub.add_parser("export", help="выгрузить данные адаптера в пакет файлов контракта")
    e.add_argument("--adapter", default="anylogic-logs", choices=["anylogic-logs", "contract"],
                   help="источник сохранённых результатов (эталонная ДСМ результатов не хранит)")
    e.add_argument("--data", default=None)
    e.add_argument("--to", required=True)
    c = sub.add_parser("conformance", help="сравнить базовый сценарий AnyLogic и эталонной модели")
    c.add_argument("--data", default=None)
    c.add_argument("--seed", type=int, default=2026)
    c.add_argument("--reps", type=int, default=50, help="репликаций эталонной модели во второй серии")
    sub.add_parser("schema", help="напечатать JSON Schema контракта (meta.json)")
    sv = sub.add_parser("serve", help="запустить API и веб-интерфейс (нужны fastapi, uvicorn)")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    args = ap.parse_args(argv)
    cfg = MethodConfig()

    if args.cmd == "schema":
        print(json.dumps(json_schema(), ensure_ascii=False, indent=1))
    elif args.cmd == "export":
        a, opt, _ = make(args.adapter, args.data)
        write_bundle(args.to, a.experiments, a.opt_runs)
        _write(os.path.join(args.to, "contract_schema.json"), json.dumps(json_schema(), ensure_ascii=False, indent=1))
        print(f"пакет контракта записан: {args.to} (экспериментов {len(a.experiments)}, запусков оптимизатора {len(a.opt_runs)})")
    elif args.cmd == "run":
        a, opt, plan = make(args.adapter, args.data, args.seed, plan_mode=args.plan, norms=args.norms,
                            opt_best=parse_opt_best(args.opt_best))
        inv = a.inventory_text() + "\n" if hasattr(a, "inventory_text") else ""
        if inv:
            print(inv)
        try:
            res = run_methodology(a, opt, plan, cfg)
        except NotAvailable as ex:
            if isinstance(a, ManualAdapter) and args.plan_out:
                n = a.write_plan(args.plan_out)
                print(f"алгоритм остановлен: {ex}; план ручных прогонов ({n} строк) → {args.plan_out}")
                return 2
            raise
        text = report(res)
        summary = res.summary()
        print(text)
        print("\n" + summary)
        if args.out:
            os.makedirs(args.out, exist_ok=True)
            _write(os.path.join(args.out, "trace.txt"), inv + "\n" * bool(inv) + text + "\n\n" + summary + "\n")
            _write(os.path.join(args.out, "summary.txt"), summary + "\n")
            _write(os.path.join(args.out, "requirements.csv"), stage8.to_csv(res.requirements))
            _write(os.path.join(args.out, "requirements.md"), stage8.to_markdown(res.requirements) + "\n")
        if isinstance(a, ManualAdapter) and args.plan_out:
            print(f"\nплан ручных прогонов: {a.write_plan(args.plan_out)} строк → {args.plan_out}")
        if res.solution is None:
            return 3
    elif args.cmd == "conformance":
        print(f"Нормативы спецификации: {CONFORMANCE_NORMS}\n")
        for rows, verdict, na, nb, n_a, n_b in conformance_series(cfg, args.data, args.seed, args.reps):
            print(render(rows, verdict, na, nb, n_a, n_b), end="\n\n")
    elif args.cmd == "serve":
        try:
            import uvicorn
            from .api.app import create_app
        except ImportError as ex:
            raise ValueError(f"для serve нужны fastapi и uvicorn: pip install fastapi uvicorn python-multipart ({ex})")
        print(f"agvmethod: API и GUI на http://{args.host}:{args.port}/ (документация API: /docs)")
        uvicorn.run(create_app(), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    sys.exit(main())
