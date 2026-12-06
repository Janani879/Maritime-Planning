"""End-to-end ASGI checks against saved maritime data and the mission engines."""
import asyncio
import json
from time import monotonic, sleep
from urllib.parse import urlsplit

import pytest

from maritime_surveillance.phase3_api import create_app


async def asgi_request(app, method, url, *, payload=None):
    target = urlsplit(url)
    body = json.dumps(payload).encode() if payload is not None else b""
    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1",
             "method": method, "scheme": "http", "path": target.path, "raw_path": target.path.encode(),
             "query_string": target.query.encode(), "root_path": "", "client": ("test", 5000),
             "server": ("test", 80), "headers": [(b"content-type", b"application/json")] if body else []}
    events = []
    consumed = False

    async def receive():
        nonlocal consumed
        if not consumed:
            consumed = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(event):
        events.append(event)

    await app(scope, receive, send)
    data = b"".join(msg.get("body", b"") for msg in events[1:])
    return events[0]["status"], dict(events[0]["headers"]), data


def request(app, method, url, payload=None):
    return asyncio.run(asgi_request(app, method, url, payload=payload))


def json_request(app, method, url, payload=None):
    code, _, data = request(app, method, url, payload)
    return code, json.loads(data)


def complete(app, key):
    endpoint = f"/api/jobs/{key}"
    expires = monotonic() + 35
    while monotonic() < expires:
        code, outcome = json_request(app, "GET", endpoint)
        assert code == 200
        if outcome["status"] == "completed":
            assert outcome["progress"] == 1.0
            return outcome["result"]
        assert outcome["status"] in ("queued", "running"), outcome
        sleep(.03)
    pytest.fail(f"Job did not complete: {key}")


@pytest.fixture(scope="module")
def app():
    server = create_app()
    yield server
    server.state.jobs.close()


def test_monthly_intelligence_and_artifacts(app):
    code, data = json_request(app, "GET", "/api/spatial/12")
    assert code == 200 and len(data["cells"]) == 505
    assert "spi" in data["layers"]
    assert data["tasks"] and data["footprints"] and data["coastline"]
    item = data["cells"][0]
    assert json_request(app, "GET", f"/api/spatial/12/cells/{item['cell_id']}")[1]["spi"] == item["spi"]
    january = json_request(app, "GET", "/api/spatial/1")[1]
    assert len(january["cells"]) == 505 and january["tasks"] == []
    assert january["cells"][0]["predictive_variance"] is None
    demo = json_request(app, "GET", "/api/demo?month=12")[1]
    assert demo["provenance"].startswith("Saved Phase 2") and demo["routes"]
    listing = json_request(app, "GET", "/api/research")[1]
    comparison = next(item for item in listing["datasets"] if item["id"] == "phase2_static")
    with_csv = request(app, "GET", comparison["csv"])
    assert with_csv[0] == 200 and b"objective" in with_csv[2].splitlines()[0]
    assert json_request(app, "GET", comparison["json"])[1][0]["algorithm"]
    gallery = json_request(app, "GET", "/api/figures")[1]["figures"]
    downloadable = next(item for item in gallery if item["pdf"])
    assert request(app, "GET", downloadable["png"])[2].startswith(b"\x89PNG")
    assert request(app, "GET", downloadable["pdf"]+"?download=true")[2].startswith(b"%PDF")
    assert json_request(app, "GET", "/api/docs/audit")[1]["text"]


@pytest.mark.parametrize("body", [
    {"month": 13},
    {"ants": 0},
    {"weights": {"priority": float("inf")}},
    {"algorithm": "made_up"},
    {"fleet": [{"name": "Vessel A", "start": "r99c99", "speed_knots": 15, "endurance_hours": 50}]},
    {"fleet": [{"name": "Vessel A", "start": "r12c07", "terminal": "r20c10", "speed_knots": 4,
                "endurance_hours": .1}]},
])
def test_invalid_missions_are_rejected_before_queueing(app, body):
    assert json_request(app, "POST", "/api/jobs/optimize", body)[0] == 422


def test_exact_mission_returns_actual_water_paths(app):
    code, handle = json_request(app, "POST", "/api/jobs/optimize", {
        "month": 12, "algorithm": "exact", "seed": 20, "iterations": 2, "ants": 2,
    })
    assert code == 202 and handle["status"] == "queued"
    result = complete(app, handle["id"])
    assert result["certificate"]["proven_optimal"]
    assert result["metrics"]["violations"] == 0 and result["routes"]
    assert all(leg["path_lonlat"] for leg in result["routes"])
    assert len(set(result["covered_cells"])) == result["metrics"]["unique_cells"]
    assert request(app, "GET", "/api/jobs/missing/")[0] in (307, 404)
    assert json_request(app, "GET", "/api/jobs/missing")[0] == 404


def test_dual_job_exposes_real_matrices_and_actions(app):
    code, handle = json_request(app, "POST", "/api/jobs/optimize", {
        "month": 12, "algorithm": "fixed_dual", "seed": 42, "iterations": 3, "ants": 2,
    })
    assert code == 202
    result = complete(app, handle["id"])
    assert result["metrics"]["violations"] == 0 and result["routes"]
    matrices = json_request(app, "GET", f"/api/jobs/{handle['id']}/pheromones")[1]["pheromones"]
    assert matrices and matrices[-1]["priority"] and matrices[-1]["information"]
    assert result["convergence"] == json_request(app, "GET", f"/api/jobs/{handle['id']}/actions")[1]["convergence"]


def test_running_job_cancels_cooperatively(app):
    code, handle = json_request(app, "POST", "/api/jobs/optimize", {
        "month": 12, "algorithm": "fixed_dual", "seed": 47, "iterations": 200, "ants": 12,
    })
    assert code == 202
    stopped = json_request(app, "DELETE", f"/api/jobs/{handle['id']}")[1]
    assert stopped["status"] == "cancelled" and stopped["result"] is None
    assert json_request(app, "GET", f"/api/jobs/{handle['id']}")[1]["status"] == "cancelled"


def test_simulation_playback_and_event_branch_preserve_executed_legs(app):
    code, handle = json_request(app, "POST", "/api/jobs/simulate", {
        "month": 12, "algorithm": "fixed_dual", "scenario": "stable",
        "strategy": "adaptive", "seed": 42, "iterations": 4, "ants": 3,
    })
    assert code == 202
    initial = complete(app, handle["id"])
    assert initial["metrics"]["violations"] == 0 and initial["trajectory"]
    start = json_request(app, "GET", f"/api/jobs/{handle['id']}/state")[1]
    assert start["epoch"] == -1 and start["executed"] == []
    first = json_request(app, "POST", f"/api/jobs/{handle['id']}/advance", {})[1]
    assert first["epoch"] == 0 and first["executed"]
    assert len(first["spatial_updates"]) == 505
    status, new = json_request(app, "POST", f"/api/jobs/{handle['id']}/event", {
        "scenario": "emerging_priority", "epoch": 1,
    })
    assert status == 202
    branched = complete(app, new["id"])
    assert [leg for leg in branched["executed"] if leg["epoch"] == 0] == first["executed"]
    assert any(row["event"] == "emerging_priority" for row in branched["trajectory"])
    status, new_plan = json_request(app, "POST", f"/api/jobs/{new['id']}/replan", {"epoch": 1})
    assert status == 202
    executed = complete(app, new_plan["id"])
    assert [leg for leg in executed["executed"] if leg["epoch"] == 0] == first["executed"]
    assert all(row["posterior_variance"] <= row["prior_variance"] for row in executed["observations"])

