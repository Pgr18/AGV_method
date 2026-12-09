"""FastAPI-приложение: запуск методики, ручной план, conformance-тест, протокол и требования в JSON.

Прототип для локального использования: без аутентификации, результаты хранятся в памяти процесса,
допускаются пути к данным на сервере (data_path). Правила методики не меняются: вызывается тот же
run_methodology, что и в CLI; текст протокола (/runs/{id}/trace?format=text) совпадает с выводом CLI.
"""
import io
import json
import math
import os
import shutil
import tempfile
import threading
import time
import uuid
import zipfile

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, PlainTextResponse, Response

from .. import __version__
from ..adapters.base import NotAvailable
from ..adapters.contract_files import ContractFileAdapter, ManualAdapter
from ..config import MethodConfig
from ..conformance import VERDICT, render
from ..contract import CHARACTERISTICS, CONTRACT_VERSION, ContractError, json_schema, write_bundle
from ..core import stage8
from ..pipeline import run_methodology
from ..plans import thesis_plan
from ..service import ADAPTERS, CONFORMANCE_NORMS, DEFAULT_DATA, conformance_series, make

STATIC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
DATA_ERRORS = (NotAvailable, ContractError, FileNotFoundError, ValueError, zipfile.BadZipFile)
MAX_ZIP_BYTES, MAX_ZIP_FILES = 500 * 2 ** 20, 5000
MAX_RUNS = 50


# ------------------------------------------------------------------ сериализация
def clean(x):
    """JSON-совместимый вид: NaN/±inf → null, кортежи → списки."""
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    return x


def report_text(res):
    """Тот же текст, что печатает CLI (cli.report)."""
    return "\n".join([res.trace.render(), "", "Таблица требований (этап 8):", stage8.to_markdown(res.requirements)])


def chart_data(trace_rows):
    """Перебор 6.4: доля опозданий (верхняя граница ДИ) по значению характеристики, по сериям."""
    pts = [r["data"] for r in trace_rows if r["data"] and r["data"].get("kind") == "scan"]
    out = {}
    for d in pts:
        key = f"{d['char']}|{d['series']}"
        out.setdefault(key, {"char": d["char"], "series": d["series"], "points": []})["points"].append(
            {"x": d["value"], "accepted": d["accepted"], "late": d["late"], "point": d["point"]})
    return list(out.values())


def result_json(res, cfg):
    rows = res.trace.to_dicts()
    counts = {}
    for r in rows:
        counts[r["code"]] = counts.get(r["code"], 0) + 1
    sol = res.solution
    summary = {"found": sol is not None, "norms_stage2": res.norms2, "verdict_counts": counts, "entries": len(rows),
               "missing": list(getattr(res, "missing", [])), "text": res.summary()}
    if sol is not None:
        summary.update({
            "n_agv": sol.point.n_agv, "point": sol.point.to_dict(), "point_label": sol.point.label(),
            "candidate_source": sol.candidate_source, "check_source": sol.check.source,
            "check_verdict": sol.verdict.word, "norms_applied": sol.norms, "minimality": sol.minimality,
            "scan_requirements": {ch: b.requirement for ch, b in sol.scans.items()},
            "robust": {ch: sc.robust for ch, sc in sol.sens.items()}})
    return clean({"summary": summary, "trace": rows, "requirements": res.requirements, "chart": chart_data(rows),
                  "limits": {"late_max_accept": cfg.late_max_accept, "backlog_max": cfg.backlog_max}})


# ------------------------------------------------------------------ загрузка данных
def _safe_extract(upload_bytes, dest):
    with zipfile.ZipFile(io.BytesIO(upload_bytes)) as z:
        infos = z.infolist()
        if len(infos) > MAX_ZIP_FILES or sum(i.file_size for i in infos) > MAX_ZIP_BYTES:
            raise ValueError("архив слишком большой")
        for i in infos:
            name = i.filename.replace("\\", "/")
            if name.startswith("/") or ".." in name.split("/") or ":" in name.split("/")[0]:
                raise ValueError(f"недопустимый путь в архиве: {i.filename}")
        z.extractall(dest)
    # архив с единственным каталогом верхнего уровня → этот каталог
    root = dest
    while True:
        items = [x for x in os.listdir(root) if not x.startswith(("__MACOSX", "."))]
        if len(items) == 1 and os.path.isdir(os.path.join(root, items[0])) \
                and not os.path.exists(os.path.join(root, "meta.json")):
            root = os.path.join(root, items[0])
        else:
            return root


def _data_dir(bundle_bytes, data_path, tmp):
    """Каталог данных: загруженный zip, путь на сервере или None (демо-данные адаптера)."""
    if bundle_bytes:
        return _safe_extract(bundle_bytes, tmp)
    if data_path:
        paths = [p for p in data_path.split(os.pathsep) if p] if os.pathsep in data_path else [data_path]
        for p in paths:
            if not os.path.isdir(p):
                raise FileNotFoundError(f"каталог не найден: {p}")
        return paths if len(paths) > 1 else paths[0]
    return None


_demo_lock = threading.Lock()
_demo_bundle = {}


def demo_bundle_dir():
    """Пакет контракта, выгруженный из демонстрационных логов AnyLogic (кэшируется на время работы процесса)."""
    with _demo_lock:
        if "dir" not in _demo_bundle:
            a, _, _ = make("anylogic-logs", None)
            d = tempfile.mkdtemp(prefix="agv_demo_bundle_")
            write_bundle(d, a.experiments, a.opt_runs)
            with open(os.path.join(d, "contract_schema.json"), "w", encoding="utf-8") as f:
                json.dump(json_schema(), f, ensure_ascii=False, indent=1)
            _demo_bundle["dir"] = d
        return _demo_bundle["dir"]


def _config(text):
    try:
        return MethodConfig.from_dict(json.loads(text) if text else {})
    except (ValueError, TypeError) as ex:
        raise HTTPException(422, f"конфигурация: {ex}")


# ------------------------------------------------------------------ приложение
def create_app():
    app = FastAPI(title="agvmethod API", version=__version__,
                  description="Методика определения технических характеристик складских AGV на основе "
                              "имитационного моделирования. Любая среда моделирования может передать результаты "
                              f"в формате контракта {CONTRACT_VERSION} (zip: meta.json, replications.csv, records.csv) "
                              "и получить протокол решений и таблицу требований. Прототип: локальный запуск, "
                              "без аутентификации, результаты в памяти.")
    runs, lock = {}, threading.Lock()

    def _execute(run_id, adapter, data, seed, n_points, cfg, tmp, norms="auto"):
        r = runs[run_id]
        r["status"], r["started"] = "running", time.time()
        try:
            a, opt, plan = make(adapter, data, seed, n_points, norms=norms)
            res = run_methodology(a, opt, plan, cfg)
            r["result"], r["text"] = result_json(res, cfg), report_text(res)
            r["adapter_name"] = a.capabilities.name
            r["status"] = "done"
        except DATA_ERRORS as ex:
            r["status"], r["error"] = "error", str(ex)
        except Exception as ex:  # noqa: BLE001 — ошибка прототипа не должна ронять сервер
            r["status"], r["error"] = "error", f"внутренняя ошибка: {type(ex).__name__}: {ex}"
        finally:
            r["finished"] = time.time()
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)

    def _get(run_id):
        r = runs.get(run_id)
        if r is None:
            raise HTTPException(404, "запуск не найден")
        return r

    def _need_done(r):
        if r["status"] != "done":
            raise HTTPException(409, f"запуск в состоянии {r['status']}" + (f": {r['error']}" if r.get("error") else ""))
        return r

    def _brief(r):
        out = {k: r.get(k) for k in ("id", "status", "adapter", "adapter_name", "source", "seed", "created", "started",
                                     "finished", "error")}
        out["duration_s"] = round(r["finished"] - r["started"], 3) if r.get("finished") and r.get("started") else None
        out["config"] = r["config"].to_dict()
        if r["status"] == "done":
            out["summary"] = r["result"]["summary"]
        return out

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(os.path.join(STATIC, "index.html"), media_type="text/html; charset=utf-8")

    @app.get("/health", tags=["служебное"])
    def health():
        return {"status": "ok", "version": __version__, "contract": CONTRACT_VERSION, "adapters": list(ADAPTERS)}

    @app.get("/config", tags=["служебное"], summary="Параметры правил методики по умолчанию")
    def config():
        return MethodConfig().to_dict()

    @app.get("/contract/schema", tags=["контракт"], summary="JSON Schema файла meta.json")
    def schema():
        return json_schema()

    @app.get("/demo/contract.zip", tags=["контракт"],
             summary="Пример пакета контракта: демонстрационные логи AnyLogic, выгруженные в контракт")
    def demo_zip():
        d, buf = demo_bundle_dir(), io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name in sorted(os.listdir(d)):
                z.write(os.path.join(d, name), name)
        return Response(buf.getvalue(), media_type="application/zip",
                        headers={"Content-Disposition": "attachment; filename=agv_contract_demo.zip"})

    @app.post("/runs", status_code=202, tags=["методика"],
              summary="Запустить методику (алгоритм 1)",
              description="adapter: contract | anylogic-logs | reference. Данные: bundle (zip пакета контракта или "
                          "каталога логов AnyLogic), либо data_path (каталог на сервере), либо demo=true "
                          "(contract — демонстрационный пакет контракта; anylogic-logs — демонстрационные логи AnyLogic; reference данных не требует). "
                          "config — JSON с заменой параметров MethodConfig. wait=true — ответ после завершения. "
                          "data_path для anylogic-logs может содержать несколько каталогов через os.pathsep; "
                          "norms: auto | base | P=..,S=.. (как --norms в CLI).")
    def create_run(adapter: str = Form("anylogic-logs"), bundle: UploadFile | None = File(None),
                   data_path: str | None = Form(None), demo: bool = Form(False), config: str | None = Form(None),
                   seed: int = Form(2026), n_points: int = Form(30), wait: bool = Form(False),
                   norms: str = Form("auto")):
        if adapter not in ("contract", "anylogic-logs", "reference"):
            raise HTTPException(422, "adapter: contract | anylogic-logs | reference (ручной режим — POST /plan)")
        if not 1 <= n_points <= 500:
            raise HTTPException(422, "n_points: 1…500")
        cfg = _config(config)
        content = bundle.file.read() if bundle is not None and bundle.filename else b""
        tmp = tempfile.mkdtemp(prefix="agv_run_") if content else None
        try:
            data = _data_dir(content, data_path, tmp)
            if data is None and demo and adapter == "contract":
                data = demo_bundle_dir()
            if data is None and adapter == "contract":
                raise ValueError("адаптер contract: загрузите zip пакета контракта, укажите data_path или demo=true")
        except DATA_ERRORS as ex:
            if tmp:
                shutil.rmtree(tmp, ignore_errors=True)
            raise HTTPException(422, str(ex))
        source = (f"загружен: {bundle.filename}" if content else data_path if data_path else
                  "демо: демонстрационный пакет контракта" if adapter == "contract" else
                  "демо: демонстрационные логи AnyLogic" if adapter == "anylogic-logs" else "эталонная ДСМ (встроенная)")
        run_id = uuid.uuid4().hex[:12]
        with lock:
            if len(runs) >= MAX_RUNS:
                for k in sorted(runs, key=lambda k: runs[k]["created"])[:len(runs) - MAX_RUNS + 1]:
                    if runs[k]["status"] in ("done", "error"):
                        runs.pop(k)
            runs[run_id] = {"id": run_id, "status": "queued", "adapter": adapter, "source": source, "seed": seed,
                            "config": cfg, "created": time.time()}
        args = (run_id, adapter, data, seed, n_points, cfg, tmp, norms)
        if wait:
            _execute(*args)
        else:
            threading.Thread(target=_execute, args=args, daemon=True).start()
        return _brief(runs[run_id])

    @app.get("/runs", tags=["методика"], summary="Список запусков (в памяти процесса)")
    def list_runs():
        return [_brief(r) for r in sorted(runs.values(), key=lambda r: r["created"], reverse=True)]

    @app.get("/runs/{run_id}", tags=["методика"], summary="Состояние запуска и сводка решения")
    def get_run(run_id: str):
        return _brief(_get(run_id))

    @app.get("/runs/{run_id}/trace", tags=["методика"],
             summary="Протокол решений: JSON (этап, код правила, вход, вердикт, код вердикта, данные) или текст CLI")
    def get_trace(run_id: str, format: str = "json"):
        r = _need_done(_get(run_id))
        if format == "text":
            return PlainTextResponse(r["text"] + "\n")
        return {"entries": r["result"]["trace"], "chart": r["result"]["chart"], "limits": r["result"]["limits"]}

    @app.get("/runs/{run_id}/requirements", tags=["методика"], summary="Таблица требований этапа 8: json | csv | md")
    def get_requirements(run_id: str, format: str = "json"):
        r = _need_done(_get(run_id))
        rows = r["result"]["requirements"]
        if format == "csv":
            return Response(stage8.to_csv(rows), media_type="text/csv; charset=utf-8",
                            headers={"Content-Disposition": f"attachment; filename=requirements_{run_id}.csv"})
        if format == "md":
            return PlainTextResponse(stage8.to_markdown(rows) + "\n")
        return rows

    @app.post("/plan", tags=["ручной режим"],
              summary="Ручной режим (прогоны запускаются вручную в среде моделирования): какие прогоны выполнить следующими",
              description="Загрузите текущий пакет контракта (или ничего — начало работы). Ответ: complete=true, "
                          "если методика выполнена; иначе — список прогонов, которые нужно выполнить в среде "
                          "моделирования и добавить в пакет, затем повторить запрос.")
    def plan(bundle: UploadFile | None = File(None), data_path: str | None = Form(None),
             config: str | None = Form(None)):
        cfg = _config(config)
        content = bundle.file.read() if bundle is not None and bundle.filename else b""
        tmp = tempfile.mkdtemp(prefix="agv_plan_")
        try:
            data = _data_dir(content, data_path, tmp) or os.path.join(tmp, "empty")
            a = ManualAdapter(data)
            out = {"complete": False, "stopped": None, "experiments_in_bundle": len(a.experiments)}
            try:
                res = run_methodology(a, a.optimizer, thesis_plan(), cfg)
                # complete — только если решение найдено; иначе — причины и недостающие данные
                out.update({"complete": res.solution is not None, "result": result_json(res, cfg)})
                if res.solution is None:
                    out["stopped"] = "решение не найдено: " + ("; ".join(res.missing) or "см. протокол")
            except NotAvailable as ex:
                out["stopped"] = str(ex)
            csv_path = os.path.join(tmp, "plan.csv")
            a.write_plan(csv_path)
            with open(csv_path, encoding="utf-8") as f:
                out["csv"] = f.read()
            out["requests"] = [{"series": s, "n_agv": p.n_agv, "chars": dict(p.chars), "n_reps": n, "seed_policy": sp}
                               for s, p, n, sp in a.requests]
            out["characteristics"] = list(CHARACTERISTICS)
            return clean(out)
        except DATA_ERRORS as ex:
            raise HTTPException(422, str(ex))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    @app.post("/conformance", tags=["conformance"],
              summary="Взаимозаменяемость сред: базовый сценарий среды A против эталонной ДСМ",
              description="Среда A — демонстрационные логи AnyLogic (по умолчанию) или загруженный пакет контракта (берётся "
                          "серия base). Возвращает таблицы TOST по p95 и долям опозданий и вердикт.")
    def conformance_ep(bundle: UploadFile | None = File(None), data_path: str | None = Form(None),
                       seed: int = Form(2026), reps: int = Form(50), config: str | None = Form(None)):
        if not 2 <= reps <= 200:
            raise HTTPException(422, "reps: 2…200")
        cfg = _config(config)
        content = bundle.file.read() if bundle is not None and bundle.filename else b""
        tmp = tempfile.mkdtemp(prefix="agv_conf_")
        try:
            base_a, name_a = None, "AnyLogic (логи, база 9 AGV)"
            if content:
                a = ContractFileAdapter(_data_dir(content, None, tmp))
                base_a = a.run(thesis_plan().base_point, cfg.n_reps_check, "independent", series="base")
                name_a = f"пакет контракта ({bundle.filename})"
            series = conformance_series(cfg, data_path, seed, reps, base_a=base_a, name_a=name_a)
            text = f"Нормативы спецификации: {CONFORMANCE_NORMS}\n\n" + "".join(
                render(*s) + "\n\n" for s in series)
            return clean({"norms": CONFORMANCE_NORMS, "text": text, "series": [
                {"a": na, "b": nb, "n_a": n_a, "n_b": n_b, "verdict": v, "verdict_text": VERDICT[v],
                 "rows": [{"metric": r.metric, "mean_a": r.mean_a, "mean_b": r.mean_b, "margin": r.margin,
                           "p_equal": r.p_equal, "p_tost": r.p_tost, "ci": list(r.ci), "status": r.status,
                           "n_needed": r.n_needed} for r in rows]}
                for rows, v, na, nb, n_a, n_b in series]})
        except DATA_ERRORS as ex:
            raise HTTPException(422, str(ex))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    return app
