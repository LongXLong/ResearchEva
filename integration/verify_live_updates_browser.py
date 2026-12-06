"""Browser regression for live per-run detail updates and stale-response guards.

All results are synthetic contract fixtures; no model request is made by the page.
"""
from __future__ import annotations
import json, os, subprocess, sys, tempfile, time
from pathlib import Path
from uuid import uuid4
import httpx
import psutil
from playwright.sync_api import sync_playwright
from research_eva import storage as s, runs as r, adapters as a
from sample_contracts import sample_archive, settings_all, seed_run, SAMPLE, write_fidelity, write_effectiveness, write_novelty

OUT = Path(os.environ.get("RESEARCH_EVA_LIVE_OUT", Path(__file__).resolve().parent / "verification_v5"))
OUT.mkdir(exist_ok=True)
DATA = Path(os.environ.get("RESEARCH_EVA_LIVE_DATA", OUT / "browser-data"))
s.DATA = DATA
API_PORT = int(os.environ.get("RESEARCH_EVA_LIVE_API_PORT", "18020"))
VITE_BASE = os.environ.get("RESEARCH_EVA_BROWSER_BASE", "http://127.0.0.1:5174").rstrip("/")

env = r.environment()
env.update(RESEARCH_EVA_DATA=str(DATA), PYTHON_DOTENV_DISABLED="1",
           HTTP_PROXY="", HTTPS_PROXY="", ALL_PROXY="", NO_PROXY="127.0.0.1,localhost")
client = httpx.Client(base_url=f"http://127.0.0.1:{API_PORT}", timeout=20)
API_PID = None


def boot():
    with (OUT / "live-api.log").open("ab") as log:
        proc = subprocess.Popen(
            [os.environ.get('RESEARCH_EVA_VERIFY_PY') or sys.executable, "-m", "uvicorn", "research_eva.api:app", "--host", "127.0.0.1", "--port", str(API_PORT)],
            cwd=s.ROOT, env=env, stdout=log, stderr=log,
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
    for _ in range(120):
        if proc.poll() is not None:
            raise RuntimeError("live-update API failed to boot")
        try:
            if client.get("/api/runtime/readiness").status_code == 200:
                global API_PID
                API_PID = proc.pid
                return proc
        except httpx.HTTPError:
            pass
        time.sleep(0.1)
    raise RuntimeError("live-update API boot timeout")


def create_task(name):
    upload = client.post("/api/packages/upload", files={"archive": ("s.zip", sample_archive())}).json()
    response = client.post("/api/evaluations", json={
        "package_path": upload["package_path"], "name": name,
        "options": {"modules": settings_all()},
        "input_overrides": {"paper": "paper.pdf", "proposal": "proposal.md", "code_root": "repo"},
    })
    response.raise_for_status()
    return response.json()["id"]


def insert_running(tid, module, mode=None):
    cfg = r.config(tid)[module]
    cfg = {**cfg, "mode": mode or cfg["mode"]}
    rid = uuid4().hex
    stamp = s.now()
    payload = {"inputs": json.loads(s.get_task(tid)["inputs"]), "settings": cfg}
    birth = psutil.Process(API_PID).create_time() if API_PID else None
    with s.connect() as db:
        db.execute(
            "INSERT INTO module_runs(id,task_id,module,mode,status,created,updated,config,stage,worker_pid,worker_birth) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (rid, tid, module, cfg["mode"], "running", stamp, stamp, json.dumps(payload, ensure_ascii=False), "SAMPLE LIVE UPDATE", API_PID, birth),
        )
    run = r.get(rid)
    directory = r.run_dir(run)
    (directory / "output").mkdir(parents=True)
    (directory / "logs").mkdir()
    r.save_json(directory / "inputs.json", payload)
    r.event(rid, "SAMPLE LIVE UPDATE: running")
    return run


def finish(run, builder, status="completed", error="", stage="SAMPLE LIVE UPDATE: published"):
    directory = r.run_dir(run)
    output = directory / "output"
    result = builder(output)
    r.save_json(directory / "projection.json", result)
    r.save_json(directory / "artifacts.json", a.index_artifacts(directory))
    r.update(run["id"], status=status, stage=stage, error=error, updated=s.now())
    r.event(run["id"], stage)
    return result


def wait_text(page, text, timeout=20):
    page.get_by_text(text, exact=False).first.wait_for(timeout=timeout * 1000)


def open_task_ui(page, tid):
    page.locator('[data-page="history"]').first.click()
    task = page.locator(f'[data-task-id="{tid}"]')
    task.wait_for(timeout=20000)
    task.click()


proc = boot()
results = []
errors = []
try:
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge", headless=True)
        page = browser.new_page(viewport={"width": 1520, "height": 1100})
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(VITE_BASE + "/plan5/")
        page.locator('[data-action="upload"]').first.wait_for()
        page.locator('[data-page="history"]').first.click()

        # 1) Two modules parallel: fidelity completes while effectiveness keeps running.
        tid = create_task("LIVE UPDATE PARALLEL - SAMPLE ONLY")
        fid = insert_running(tid, "fidelity")
        eff = insert_running(tid, "effectiveness")
        open_task_ui(page, tid)
        page.locator('[data-stage="fidelity"]').wait_for()
        page.locator('[data-stage="fidelity"]').click()
        page.get_by_text("Module running", exact=False).first.wait_for()
        finish(fid, write_fidelity)
        page.locator(".fidelity-block").wait_for(timeout=20000)
        assert "Inconsistent / Unconfirmed · white" in page.locator(".saved-level").first.inner_text()
        assert any(x["id"] == eff["id"] and x["status"] == "running" for x in client.get(f"/api/evaluations/{tid}/progress").json()["runs"])
        results.append({"scenario": "parallel completion", "task_id": tid, "actual": "fidelity result appeared while effectiveness remained running"})

        # 2) One module fails, another keeps running.
        tid_fail = create_task("LIVE UPDATE FAILURE - SAMPLE ONLY")
        keep_running = insert_running(tid_fail, "fidelity")
        nov = insert_running(tid_fail, "novelty")
        page.locator('[data-page="history"]').first.click()
        open_task_ui(page, tid_fail)
        page.locator('[data-stage="novelty"]').wait_for()
        page.locator('[data-stage="novelty"]').click()
        finish(nov, lambda output: (r.save_json(output / "partial.json", {"sample": SAMPLE}) or {"cases": []}),
               status="failed", error="SAMPLE FAILURE STAGE: controlled fixture", stage="SAMPLE FAILURE STAGE")
        wait_text(page, "SAMPLE FAILURE STAGE")
        assert any(x["id"] == keep_running["id"] and x["status"] == "running" for x in client.get(f"/api/evaluations/{tid_fail}/progress").json()["runs"])
        results.append({"scenario": "failure detail while parallel module running", "task_id": tid_fail, "actual": "failed stage/error appeared; fidelity still running"})

        # 3) Historical run selected while a newer run finishes; selection and evidence link stay.
        tid_hist = create_task("LIVE UPDATE HISTORY - SAMPLE ONLY")
        old = seed_run(tid_hist, "effectiveness")
        new = insert_running(tid_hist, "effectiveness")
        page.locator('[data-page="history"]').first.click()
        open_task_ui(page, tid_hist)
        page.locator('[data-stage="effectiveness"]').wait_for()
        page.locator('[data-stage="effectiveness"]').click()
        page.locator('[data-run-selection="effectiveness"]').select_option(old["id"])
        old_link = page.locator('.effectiveness-requirement').first
        old_link.wait_for()
        old_href = page.locator('a').filter(has_text="Trace requirements, reported experiments, and paper evidence").first.get_attribute("href")
        finish(new, write_effectiveness, stage="SAMPLE LIVE UPDATE: new run published")
        time.sleep(2.0)
        assert page.locator('[data-run-selection="effectiveness"]').input_value() == old["id"]
        assert page.locator('a').filter(has_text="Trace requirements, reported experiments, and paper evidence").first.get_attribute("href") == old_href
        results.append({"scenario": "historical run while new run finishes", "task_id": tid_hist, "old_run": old["id"], "new_run": new["id"], "actual": "selection and evidence link stayed on the historical run"})

        # 4) Rapid run switch with a deliberately delayed old detail response.
        tid_switch = create_task("LIVE UPDATE SWITCH - SAMPLE ONLY")
        fast = seed_run(tid_switch, "effectiveness")
        slow = insert_running(tid_switch, "effectiveness")
        output = r.run_dir(fast) / "output"
        fast_result = write_effectiveness(output, "paper")
        fast_result["conclusion"] = "NEW RUN VIEW ONLY"
        r.save_json(r.run_dir(fast) / "projection.json", fast_result)
        r.save_json(r.run_dir(fast) / "artifacts.json", a.index_artifacts(r.run_dir(fast)))
        r.update(fast["id"], updated=s.now())
        delayed = {"done": False}

        def delay_slow(route):
            time.sleep(1.5)
            delayed["done"] = True
            route.continue_()

        page.route(f"**/api/evaluations/{tid_switch}/runs/*", delay_slow)
        page.locator('[data-page="history"]').first.click()
        open_task_ui(page, tid_switch)
        page.locator('[data-stage="effectiveness"]').wait_for()
        page.locator('[data-stage="effectiveness"]').click()
        r.update(slow["id"], updated=s.now(), stage="SLOW RUN UPDATED")
        page.wait_for_timeout(1600)
        page.locator('[data-run-selection="effectiveness"]').select_option(fast["id"])
        wait_text(page, "NEW RUN VIEW ONLY")
        assert delayed["done"]
        assert page.locator('[data-run-selection="effectiveness"]').input_value() == fast["id"]
        page.unroute(f"**/api/evaluations/{tid_switch}/runs/*")
        results.append({"scenario": "late run-detail response", "task_id": tid_switch, "actual": "delayed old response did not replace the newly selected run"})

        # 5) Detail request fails once, retry works, progress polling continues.
        tid_retry = create_task("LIVE UPDATE RETRY - SAMPLE ONLY")
        retry_run = insert_running(tid_retry, "fidelity")
        keep_retry = insert_running(tid_retry, "effectiveness")
        page.locator('[data-page="history"]').first.click()
        open_task_ui(page, tid_retry)
        page.locator('[data-stage="fidelity"]').wait_for()
        attempts = {"n": 0}

        def fail_once(route):
            attempts["n"] += 1
            if attempts["n"] == 1:
                route.fulfill(status=500, content_type="application/json", body=json.dumps({"detail": "TRANSIENT DETAIL TEST"}))
            else:
                route.continue_()

        page.route(f"**/api/evaluations/{tid_retry}/runs/{retry_run['id']}", fail_once)
        page.locator('[data-stage="fidelity"]').click()
        finish(retry_run, write_fidelity)
        wait_text(page, "Could not load details")
        page.locator('[data-retry-run]').first.click()
        page.locator(".fidelity-block").wait_for(timeout=20000)
        time.sleep(2.0)
        assert not errors
        page.unroute(f"**/api/evaluations/{tid_retry}/runs/{retry_run['id']}")
        results.append({"scenario": "detail failure and retry", "task_id": tid_retry, "attempts": attempts["n"], "actual": "first detail request failed, retry loaded the result, progress polling stayed active"})

        # 7) Progress payload excludes full projections/trees/report bodies.
        big = insert_running(tid_retry, "novelty")
        big_output = r.run_dir(big) / "output"
        big_output.mkdir(exist_ok=True)
        r.save_json(r.run_dir(big) / "projection.json", {"blocks": [{"sentinel": "FULL-TREE-SENTINEL", "payload": "X" * 4_000_000}]})
        progress = client.get(f"/api/evaluations/{tid_retry}/progress").content
        assert b"FULL-TREE-SENTINEL" not in progress
        assert len(progress) < 100_000
        results.append({"scenario": "light progress", "task_id": tid_retry, "progress_bytes": len(progress), "actual": "progress omitted the full projection body"})

        assert not errors, errors
        browser.close()
    (OUT / "live-update-acceptance.json").write_text(json.dumps({
        "synthetic_only": True,
        "real_model_evaluation": False,
        "checks": results,
        "page_errors": errors,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Live update browser acceptance passed", flush=True)
finally:
    proc.terminate()
    try:
        proc.wait(10)
    except subprocess.TimeoutExpired:
        proc.kill()
    client.close()
