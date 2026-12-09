"""API (прототип): эндпоинты, совпадение с CLI, ручной режим, conformance, ошибки ввода."""
import io
import json
import pathlib
import zipfile

import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from agvmethod.api.app import create_app  # noqa: E402
from agvmethod.config import MethodConfig  # noqa: E402

THESIS = pathlib.Path(__file__).resolve().parents[1] / "thesis"


@pytest.fixture(scope="module")
def client():
    return TestClient(create_app())


@pytest.fixture(scope="module")
def demo_zip(client):
    r = client.get("/demo/contract.zip")
    assert r.status_code == 200
    return r.content


def _run(client, **form):
    files = {"bundle": ("bundle.zip", form.pop("bundle"), "application/zip")} if "bundle" in form else None
    r = client.post("/runs", data={"wait": "true", **form}, files=files)
    assert r.status_code == 202, r.text
    return r.json()


def test_health_config_schema_gui(client):
    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/config").json() == MethodConfig().to_dict()
    assert "properties" in client.get("/contract/schema").json()
    page = client.get("/")
    assert page.status_code == 200 and "Протокол решений" in page.text
    assert "http://" not in page.text and "https://" not in page.text      # без внешних ресурсов (офлайн)
    assert "/runs" in client.get("/openapi.json").json()["paths"]


def test_config_roundtrip_and_validation():
    cfg = MethodConfig.from_dict(MethodConfig().to_dict())
    assert cfg == MethodConfig()
    assert MethodConfig.from_dict({"ci_two_sided_accept": False}).ci_two_sided_accept is False
    for bad in ({"nope": 1}, {"n_reps_check": 2.5}, {"ci_two_sided_norm": "yes"}):
        with pytest.raises(ValueError):
            MethodConfig.from_dict(bad)


def test_anylogic_run_matches_thesis_trace(client):
    st = _run(client, adapter="anylogic-logs")
    assert st["status"] == "done" and st["summary"]["n_agv"] == 5
    assert st["summary"]["norms_stage2"] == {"P": 468.0, "S": 285.0}
    assert st["summary"]["scan_requirements"]["speed"] == pytest.approx(1.7)
    text = client.get(f"/runs/{st['id']}/trace", params={"format": "text"}).text
    assert text == (THESIS / "trace_anylogic.txt").read_text(encoding="utf-8")   # числа ВКР не изменились
    tr = client.get(f"/runs/{st['id']}/trace").json()
    codes = {e["code"] for e in tr["entries"]}
    assert {"ok", "fail", "requirement"} <= codes
    assert any(e["rule_id"] == "6.1" and e["data"]["kind"] == "check" for e in tr["entries"])
    scan = next(s for s in tr["chart"] if s["series"] == "scan")
    assert [p["x"] for p in scan["points"]] == [1.4, 1.5, 1.6, 1.7, 1.8, 1.9, 2.0]
    assert scan["points"][0]["accepted"] is False and scan["points"][-1]["accepted"] is True
    req = client.get(f"/runs/{st['id']}/requirements").json()
    assert req[0]["requirement"] == "5 AGV"
    csv_text = client.get(f"/runs/{st['id']}/requirements", params={"format": "csv"}).text
    assert csv_text.startswith("param;unit;target;requirement;basis")
    json.dumps(tr, allow_nan=False)                                                  # строгий JSON


def test_contract_bundle_upload_gives_same_decision(client, demo_zip):
    st = _run(client, adapter="contract", bundle=demo_zip)
    assert st["status"] == "done", st.get("error")
    assert st["summary"]["n_agv"] == 5 and st["summary"]["point"]["chars"]["speed"] == pytest.approx(1.932)
    assert client.get(f"/runs/{st['id']}/trace", params={"format": "text"}).text == \
        (THESIS / "trace_anylogic.txt").read_text(encoding="utf-8")


def test_reference_run_async(client):
    import time
    r = client.post("/runs", data={"adapter": "reference"})
    assert r.status_code == 202
    rid = r.json()["id"]
    for _ in range(300):
        st = client.get(f"/runs/{rid}").json()
        if st["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    assert st["status"] == "done", st.get("error")
    text = client.get(f"/runs/{rid}/trace", params={"format": "text"}).text
    assert text == (THESIS / "trace_reference.txt").read_text(encoding="utf-8")


def test_plan_manual_loop(client, demo_zip):
    p = client.post("/plan").json()                  # начало: нужен базовый сценарий
    assert p["complete"] is False and len(p["requests"]) == 1
    assert p["requests"][0]["series"] == "base" and p["requests"][0]["n_agv"] == 9
    assert p["csv"].splitlines()[0].startswith("series;n_agv")
    full = client.post("/plan", files={"bundle": ("b.zip", demo_zip, "application/zip")}).json()
    assert full["complete"] is True and full["result"]["summary"]["n_agv"] == 5


def test_conformance_matches_cli(client):
    c = client.post("/conformance", data={"reps": "50"}).json()
    assert [s["verdict"] for s in c["series"]][:2] == ["различается", "различается"]
    assert c["text"] == (THESIS / "conformance.txt").read_text(encoding="utf-8")


def test_input_errors(client):
    assert client.post("/runs", data={"adapter": "manual"}).status_code == 422
    assert client.post("/runs", data={"adapter": "contract"}).status_code == 422
    assert client.post("/runs", data={"config": '{"bad_param": 1}'}).status_code == 422
    assert client.post("/runs", data={"config": "{not json"}).status_code == 422
    assert client.get("/runs/nope").status_code == 404
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("../evil.txt", "x")
    r = client.post("/runs", data={"adapter": "contract"}, files={"bundle": ("e.zip", buf.getvalue(), "application/zip")})
    assert r.status_code == 422 and "недопустимый путь" in r.json()["detail"]
    bad = client.post("/runs", data={"adapter": "contract", "wait": "true"},
                      files={"bundle": ("x.zip", b"not a zip", "application/zip")})
    assert bad.status_code == 422


def test_config_override_changes_only_that_run(client):
    st = _run(client, adapter="anylogic-logs", config=json.dumps({"late_max_accept": 0.01}))
    assert st["status"] == "done" and st["config"]["late_max_accept"] == 0.01
    assert _run(client, adapter="anylogic-logs")["config"]["late_max_accept"] == 0.05
