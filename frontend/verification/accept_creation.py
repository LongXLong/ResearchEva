"""Frontend task-composer acceptance: real browser + real integration service.

Check material submission without paid model calls. Write outputs to frontend/verification/。
Usage: start the integration service first(8010) and  Vite(5174)，then run python accept_creation.py
"""
from __future__ import annotations

import json
import sys
import zipfile
import hashlib
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

HERE = Path(__file__).resolve().parent
FIX = HERE / "fixtures"
SHOTS = HERE / "screenshots"
SHOTS.mkdir(exist_ok=True)
API = "http://127.0.0.1:8010/api"
UI = "http://127.0.0.1:5174/plan5/"
DATA = HERE.parents[1] / "integration" / "data"

results: list[dict] = []
page_errors: list[str] = []
aborted_urls: set[str] = set()


def console_error(msg):
    if msg.type != "error":
        return
    url = (msg.location or {}).get("url", "")
    if url in aborted_urls and "ERR_FAILED" in msg.text:
        return
    page_errors.append(f"console.{msg.type}: {msg.text} @ {msg.location}")


def record(scenario: str, name: str, ok: bool, detail=""):
    results.append({"scenario": scenario, "name": name, "ok": bool(ok), "detail": str(detail)})
    print(f"{'PASS' if ok else 'FAIL'} [{scenario}] {name}" + (f" — {detail}" if detail else ""))
    if not ok:
        raise AssertionError(f"[{scenario}] {name}: {detail}")


def open_composer(page):
    page.goto(UI)
    page.locator('.top-create').first.click()
    page.locator(".composer-page").wait_for()
    page.wait_for_function("() => document.querySelectorAll('[data-cmp-toggle]').length === 3")


def toggle(page, direction, on=True):
    box = page.locator(f'[data-cmp-toggle="{direction}"]')
    if box.is_checked() != on:
        box.click()
    page.wait_for_timeout(80)


def pick(page, slot, filename, direction=None):
    scope = f'.cmp-dir[data-direction="{direction}"] ' if direction else ""
    page.locator(f'{scope}[data-cmp-pick="{slot}"]').first.set_input_files(str(FIX / filename))
    page.wait_for_function(
        """([slot, name]) => {
            const row = document.querySelector(`.cmp-mat[data-slot="${slot}"]`);
            if (!row) return false;
            const text = row.textContent || '';
            return text.includes(name) || row.classList.contains('has-error');
        }""",
        arg=[slot, filename],
    )
    page.wait_for_timeout(120)


def paper_names(page):
    return page.eval_on_selector_all(
        '.cmp-mat[data-slot="paper"] .cmp-mat-value b', "nodes => nodes.map(n => n.textContent)"
    )


def badges(page, slot):
    return page.eval_on_selector_all(
        f'.cmp-mat[data-slot="{slot}"] .cmp-badge', "nodes => nodes.map(n => n.textContent)"
    )


def slot_dir(page, slot):
    select = page.locator(f'[data-cmp-root="{slot}"]')
    if select.count():
        return select.input_value()
    return page.locator(f'.cmp-mat[data-slot="{slot}"] .cmp-mat-value code').text_content()


def upload_and_scan(page):
    with page.expect_response(lambda r: r.url.endswith("/api/packages/inspect"), timeout=60000):
        page.locator('[data-cmp-action="upload"]').click()
    page.wait_for_function("() => document.querySelector('.cmp-upload')?.dataset.phase === 'ready'")
    return page.evaluate("() => document.querySelector('.cmp-facts code')?.textContent")


def save_task(page, name):
    page.locator("[data-cmp-name]").fill(name)
    with page.expect_response(
        lambda r: r.url.endswith("/api/evaluations") and r.request.method == "POST", timeout=60000
    ) as created:
        page.locator('[data-cmp-action="save"]').click()
    response = created.value
    assert response.status == 200, f"create failed {response.status} {response.text()}"
    return response.json()


def package_paths(package_id):
    with zipfile.ZipFile(DATA / "packages" / package_id / "upload.zip") as archive:
        return archive.namelist()


def package_digest(package_id, entry):
    with zipfile.ZipFile(DATA / "packages" / package_id / "upload.zip") as archive:
        return hashlib.sha256(archive.read(entry)).hexdigest()


def package_text(package_id, entry):
    with zipfile.ZipFile(DATA / "packages" / package_id / "upload.zip") as archive:
        return archive.read(entry).decode("utf-8")


def fixture_digest(filename):
    return hashlib.sha256((FIX / filename).read_bytes()).hexdigest()


def reopen_intake(page, task_id):
    page.goto(UI)
    page.locator('[data-page="history"]').first.click()
    page.locator(f'[data-task-id="{task_id}"]').first.click()
    page.locator('.stage-item[data-stage="intake"]').wait_for()
    page.locator('.stage-item[data-stage="intake"]').click()


def import_package(page, filename):
    page.locator('[data-cmp-pick="__import"]').set_input_files(str(FIX / filename))
    page.wait_for_function(
        "() => ['ready','stale','error'].includes(document.querySelector('.cmp-upload')?.dataset.phase)", timeout=60000)


def run(browser):
    context = browser.new_context(viewport={"width": 1440, "height": 1000})
    page = context.new_page()
    page.on("pageerror", lambda exc: page_errors.append(str(exc)))
    page.on("console", console_error)

    # ---------- Scenario 1：Select only Idea Effectiveness → Assess a paper using one PDF save successfully ----------
    s = "S1 Effectiveness only"
    open_composer(page)
    record(s, "All three modules are initially unchecked",
           page.eval_on_selector_all("[data-cmp-toggle]", "n => n.every(x => !x.checked)"))
    record(s, "No materials appear before selecting a module", page.locator(".cmp-mat").count() == 0)
    toggle(page, "effectiveness")
    record(s, "Effectiveness defaults to paper assessment",
           page.locator('[data-cmp-effectiveness-mode="paper"]').get_attribute("class").find("is-active") >= 0)
    record(s, "Source code is not required", page.locator('[data-cmp-pick="code"]').count() == 0)
    record(s, "Execution mode respects availability restrictions",
           page.locator('[data-cmp-effectiveness-mode="execute"]').is_disabled())
    pick(page, "paper", "paper.pdf", "effectiveness")
    record(s, "Selection displays the selected state", badges(page, "paper") == ["Selected "], badges(page, "paper"))
    record(s, "Save button is enabled", page.locator('[data-cmp-action="save"]').is_enabled())
    page.screenshot(path=str(SHOTS / "s1-validity-only.png"), full_page=True)
    task1 = save_task(page, "ACCEPT S1 validity only")
    record(s, "Save succeeds without requiring code", "code_root" not in task1["inputs"], json.dumps(task1["inputs"], ensure_ascii=False))
    record(s, "Only effectiveness is enabled",
           [m for m, v in task1["config"].items() if v["enabled"]] == ["effectiveness"],
           json.dumps({m: v["enabled"] for m, v in task1["config"].items()}))
    record(s, "Paper path is stored in the task", task1["inputs"]["paper"] == "paper/paper.pdf", task1["inputs"]["paper"])

    # ---------- Scenario 2：Share one paper across three modules + Submitted archive contains only one PDF ----------
    s = "S2 Shared paper"
    open_composer(page)
    toggle(page, "fidelity")
    pick(page, "paper", "paper.pdf", "fidelity")
    toggle(page, "effectiveness")
    toggle(page, "novelty")
    names = paper_names(page)
    record(s, "All three locations show the same filename", names == ["paper.pdf"] * 3, names)
    record(s, "A newly selected module reuses the shared paper",
           page.locator('.cmp-dir[data-direction="novelty"] .cmp-mat[data-slot="paper"] .cmp-mat-value b').text_content() == "paper.pdf")
    pick(page, "code", "repo-main.zip", "fidelity")
    record(s, "source code ZIP Detect the top-level repository directory",
           "demo-repo-main" in page.locator('.cmp-mat[data-slot="code"] .cmp-mat-meta').first.text_content(),
           page.locator('.cmp-mat[data-slot="code"] .cmp-mat-meta').first.text_content())
    record(s, "code_root Points to the actual code directory",
           page.locator('[data-cmp-root="code"]').input_value() == "code/demo-repo-main",
           page.locator('[data-cmp-root="code"]').input_value())
    pick(page, "space", "space.zip", "novelty")
    record(s, "Detect the frozen landscape directory",
           page.locator('[data-cmp-root="space"]').input_value() == "space/frozen-space"
           if page.locator('[data-cmp-root="space"]').count() else True)
    package2 = upload_and_scan(page)
    record(s, "Successful scanning marks the upload complete", set(badges(page, "paper")) == {"Uploaded"}, badges(page, "paper"))
    entries = package_paths(package2)
    pdfs = [p for p in entries if p.lower().endswith(".pdf")]
    record(s, "In the submitted archive PDF there is only one", pdfs == ["paper/paper.pdf"], pdfs)
    record(s, "Relative source-code directory structure is preserved", "code/demo-repo-main/src/demo/main.py" in entries, len(entries))
    page.screenshot(path=str(SHOTS / "s2-shared-paper.png"), full_page=True)
    task2 = save_task(page, "ACCEPT S2 shared paper")
    record(s, "All three modules are enabled", all(v["enabled"] for v in task2["config"].values()))
    record(s, "Submitted settings reference the shared paper and code directory",
           task2["inputs"] == {"paper": "paper/paper.pdf", "code_root": "code/demo-repo-main"},
           json.dumps(task2["inputs"], ensure_ascii=False))
    record(s, "Novelty references the frozen landscape", task2["config"]["novelty"]["space_path"] == "space/frozen-space",
           task2["config"]["novelty"]["space_path"])

    # ---------- Scenario 3：Replace the shared paper / Uncheck and recheck / Switch modes ----------
    s = "S3 Replacement and retention"
    open_composer(page)
    toggle(page, "fidelity")
    toggle(page, "effectiveness")
    toggle(page, "novelty")
    pick(page, "paper", "paper.pdf", "fidelity")
    pick(page, "code", "repo-main.zip", "fidelity")
    pick(page, "space", "space.zip", "novelty")

    toggle(page, "novelty", False)
    record(s, "Other modules retain the paper after one is unchecked", paper_names(page) == ["paper.pdf"] * 2, paper_names(page))
    toggle(page, "novelty")
    record(s, "Rechecking retains the selected file", paper_names(page) == ["paper.pdf"] * 3, paper_names(page))
    record(s, "Rechecking retains landscape materials",
           page.locator('.cmp-mat[data-slot="space"] .cmp-mat-value code').text_content() == "space/frozen-space")

    page.locator('[data-cmp-effectiveness-mode="plan"]').click()
    record(s, "Plan mode hides the paper input",
           page.locator('.cmp-dir[data-direction="effectiveness"] [data-cmp-pick="paper"]').count() == 0)
    record(s, "Plan mode shows the proposal input",
           page.locator('.cmp-dir[data-direction="effectiveness"] [data-cmp-pick="proposal"]').count() == 1)
    pick(page, "proposal", "proposal.md", "effectiveness")
    page.locator('[data-cmp-effectiveness-mode="paper"]').click()
    record(s, "Returning to paper mode retains its filename", paper_names(page) == ["paper.pdf"] * 3, paper_names(page))
    page.locator('[data-cmp-effectiveness-mode="plan"]').click()
    record(s, "Proposal file survives mode switching",
           page.locator('.cmp-mat[data-slot="proposal"] .cmp-mat-value b').text_content() == "proposal.md")

    page.locator('.cmp-dir[data-direction="fidelity"] [data-cmp-pick="paper"]').set_input_files(str(FIX / "paper2.pdf"))
    page.locator(".cmp-confirm").wait_for()
    affected = page.eval_on_selector_all(".cmp-confirm li", "n => n.map(x => x.textContent)")
    record(s, "Replacement identifies affected selected modules", len(affected) == 2, affected)
    page.wait_for_timeout(300)
    page.screenshot(path=str(SHOTS / "s3-replace-confirm.png"))
    page.locator('[data-cmp-action="confirm-replace"]').click()
    page.wait_for_function("() => !document.querySelector('.cmp-confirm')")
    page.wait_for_function("() => document.querySelectorAll('.cmp-mat[data-slot=\"paper\"] .cmp-mat-value b').length === 2")
    record(s, "Replacement updates all locations", paper_names(page) == ["paper2.pdf"] * 2, paper_names(page))
    package3 = upload_and_scan(page)
    entries3 = package_paths(package3)
    record(s, "Archive still contains only one replacement paper",
           [p for p in entries3 if p.lower().endswith(".pdf")] == ["paper/paper2.pdf"],
           [p for p in entries3 if p.lower().endswith(".pdf")])
    record(s, "Old paper is absent", "paper/paper.pdf" not in entries3)
    task3 = save_task(page, "ACCEPT S3 replace and modes")
    record(s, "Plan mode submits proposal rather than unused materials",
           task3["inputs"] == {"paper": "paper/paper2.pdf", "proposal": "proposal/proposal.md", "code_root": "code/demo-repo-main"},
           json.dumps(task3["inputs"], ensure_ascii=False))
    record(s, "Effectiveness mode is plan", task3["config"]["effectiveness"]["mode"] == "plan")

    # Unselected-module materials are absent from submitted settings
    s = "S3b Reference only materials required by the current mode"
    open_composer(page)
    toggle(page, "effectiveness")
    pick(page, "paper", "paper.pdf", "effectiveness")
    toggle(page, "fidelity")
    pick(page, "code", "repo-main.zip", "fidelity")
    toggle(page, "fidelity", False)
    task3b = save_task(page, "ACCEPT S3b scoped inputs")
    record(s, "Unchecking fidelity stops submission of code_root",
           task3b["inputs"] == {"paper": "paper/paper.pdf"}, json.dumps(task3b["inputs"], ensure_ascii=False))

    # ---------- Scenario 4：Source archive with a top-level folder ZIP，Save and reopen ----------
    s = "S4 Save and reopen"
    page.goto(UI)
    page.locator('[data-page="history"]').first.click()
    page.locator(f'[data-task-id="{task2["id"]}"]').first.click()
    page.locator('.stage-item[data-stage="intake"]').wait_for()
    page.locator('.stage-item[data-stage="intake"]').click()
    page.locator('[data-input-override="code_root"]').wait_for()
    record(s, "Paper path is correct after reopening",
           page.locator('[data-input-override="paper"]').input_value() == "paper/paper.pdf",
           page.locator('[data-input-override="paper"]').input_value())
    record(s, "After reopening code_root is correct",
           page.locator('[data-input-override="code_root"]').input_value() == "code/demo-repo-main",
           page.locator('[data-input-override="code_root"]').input_value())
    materials = httpx.get(f"{API}/evaluations/{task2['id']}/materials", timeout=30, trust_env=False).json()
    record(s, "Task material scan detects the code directory",
           "code/demo-repo-main" in materials["input_candidates"]["code_roots"],
           materials["input_candidates"]["code_roots"])
    task_code = DATA / "tasks" / task2["id"] / "materials" / "code" / "demo-repo-main"
    sources = sorted(p.relative_to(task_code).as_posix() for p in task_code.rglob("*.py"))
    record(s, "code_root Source files exist in that directory", bool(sources), sources)
    record(s, "Task paper file exists",
           (DATA / "tasks" / task2["id"] / "materials" / "paper" / "paper.pdf").is_file())
    page.screenshot(path=str(SHOTS / "s4-reopened-task.png"), full_page=True)

    # ---------- Scenario 5：Import a complete artifact archive / Damaged source archive ZIP ----------
    s = "S5 Import artifact archive"
    open_composer(page)
    page.locator('[data-cmp-pick="__import"]').set_input_files(str(FIX / "full-package.zip"))
    page.wait_for_function("() => document.querySelector('.cmp-upload')?.dataset.phase === 'ready'", timeout=60000)
    record(s, "Import fills the paper field", paper_names(page) and paper_names(page)[0] == "paper.pdf", paper_names(page))
    record(s, "Import fills the code directory", slot_dir(page, "code") == "repo", slot_dir(page, "code"))
    record(s, "Import selects modules based on materials",
           page.locator('[data-cmp-toggle="fidelity"]').is_checked()
           and page.locator('[data-cmp-toggle="effectiveness"]').is_checked())
    record(s, "Imported materials are marked uploaded", set(badges(page, "paper")) == {"Uploaded"}, badges(page, "paper"))
    record(s, "Imported task can be saved immediately", page.locator('[data-cmp-action="save"]').is_enabled())
    toggle(page, "novelty")
    record(s, "Imported frozen landscape is available for novelty", slot_dir(page, "space") == "space", slot_dir(page, "space"))
    page.screenshot(path=str(SHOTS / "s5-imported-package.png"), full_page=True)
    task5 = save_task(page, "ACCEPT S5 imported package")
    record(s, "Imported task inputs is correct",
           task5["inputs"] == {"paper": "paper.pdf", "code_root": "repo"},
           json.dumps(task5["inputs"], ensure_ascii=False))
    record(s, "Imported task references the frozen landscape", task5["config"]["novelty"]["space_path"] == "space",
           task5["config"]["novelty"]["space_path"])

    s = "S5b Multiple candidates require explicit selection"
    open_composer(page)
    page.locator('[data-cmp-pick="__import"]').set_input_files(str(FIX / "ambiguous.zip"))
    page.wait_for_function("() => document.querySelector('.cmp-upload')?.dataset.phase === 'ready'", timeout=60000)
    toggle(page, "fidelity")
    record(s, "Multiple paper candidates require a choice",
           page.locator('[data-cmp-choose="paper"]').count() == 1
           and page.locator('[data-cmp-choose="paper"]').input_value() == "")
    record(s, "Multiple code candidates require a choice",
           page.locator('[data-cmp-root="code"]').input_value() == "")
    record(s, "Save remains disabled until selection", page.locator('[data-cmp-action="save"]').is_disabled())
    page.locator('[data-cmp-choose="paper"]').select_option("b.pdf")
    page.locator('[data-cmp-root="code"]').select_option("two")
    record(s, "Save becomes available after selection", page.locator('[data-cmp-action="save"]').is_enabled())
    task5b = save_task(page, "ACCEPT S5b explicit choice")
    record(s, "Submit the selected candidate",
           task5b["inputs"] == {"paper": "b.pdf", "code_root": "two"},
           json.dumps(task5b["inputs"], ensure_ascii=False))

    s = "S5c Damaged source archive ZIP"
    open_composer(page)
    toggle(page, "fidelity")
    pick(page, "paper", "paper.pdf", "fidelity")
    pick(page, "code", "corrupt.zip", "fidelity")
    error_text = page.locator('.cmp-mat[data-slot="code"] .cmp-mat-error').text_content()
    record(s, "Damaged archive shows an error on its material field", "Damaged" in error_text or "central directory" in error_text, error_text)
    record(s, "Damage prevents saving", page.locator('[data-cmp-action="save"]').is_disabled())
    record(s, "Damaged archive does not affect the paper selection", paper_names(page) == ["paper.pdf"], paper_names(page))
    page.screenshot(path=str(SHOTS / "s5c-corrupt-zip.png"), full_page=True)
    pick(page, "code", "repo-main.zip", "fidelity")
    record(s, "Replacing the file clears the error", page.locator('.cmp-mat[data-slot="code"] .cmp-mat-error').count() == 0)
    record(s, "Replacement allows saving", page.locator('[data-cmp-action="save"]').is_enabled())
    task5c = save_task(page, "ACCEPT S5c corrupt then retry")
    record(s, "Task materials are correct after retry",
           task5c["inputs"] == {"paper": "paper/paper.pdf", "code_root": "code/demo-repo-main"},
           json.dumps(task5c["inputs"], ensure_ascii=False))

    s = "S5d Upload failure retains the selection"
    open_composer(page)
    toggle(page, "effectiveness")
    pick(page, "paper", "paper.pdf", "effectiveness")
    def abort_upload(route):
        aborted_urls.add(route.request.url)
        route.abort()

    page.route("**/api/packages/upload", abort_upload)
    page.locator('[data-cmp-action="upload"]').click()
    page.wait_for_function("() => document.querySelector('.cmp-upload')?.dataset.phase === 'error'")
    record(s, "Selected file survives upload failure", paper_names(page) == ["paper.pdf"], paper_names(page))
    record(s, "Retry remains available", page.locator('[data-cmp-action="upload"]').is_enabled())
    page.unroute("**/api/packages/upload")
    upload_and_scan(page)
    record(s, "Successful retry marks the upload complete", set(badges(page, "paper")) == {"Uploaded"}, badges(page, "paper"))

    # ---------- Scenario 7：Assess only idea，Save and reopen using text fields ----------
    s = "S7 Only assess idea"
    open_composer(page)
    toggle(page, "novelty")
    page.locator('[data-cmp-novelty-input="idea"]').click()
    page.locator('[data-cmp-novelty-mode="build"]').click()
    submit_text = page.locator(".cmp-submit").inner_text()
    record(s, "Empty fields request input idea rather than a file",
           "Enter the research  idea" in submit_text and "material files" not in submit_text, submit_text)
    record(s, "Save is disabled while fields are empty", page.locator('[data-cmp-action="save"]').is_disabled())
    idea_problem = "Prototype shift impairs few-shot classification generalization"
    idea_solution = "Correct prototypes with contrastive loss and task-adaptive weights"
    idea_domain = "Few-shot image classification"
    page.locator('[data-cmp-field="novelty.idea.title"]').fill("Few-shot contrastive prototype network")
    page.locator('[data-cmp-field="novelty.idea.problem_text"]').fill(idea_problem)
    page.locator('[data-cmp-field="novelty.idea.solution_text"]').fill(idea_solution)
    page.locator('[data-cmp-field="novelty.domain"]').fill(idea_domain)
    page.wait_for_timeout(150)
    submit_text = page.locator(".cmp-submit").inner_text()
    record(s, "Completed text fields need no additional files", "material files" not in submit_text, submit_text)
    record(s, "Completed text fields enable saving", page.locator('[data-cmp-action="save"]').is_enabled())
    record(s, "Readiness and save messages agree",
           "Materials ready; can start" in page.locator(".cmp-readiness").inner_text(),
           page.locator(".cmp-readiness").inner_text())
    record(s, "Progress indicator uses idea for readiness", "1 / 1  ready" in page.locator(".cmp-flow").inner_text(),
           page.locator(".cmp-flow").inner_text())
    record(s, "Explanation idea Text is packaged for submission",
           "idea/research_idea.md" in page.locator(".cmp-upload").inner_text(),
           page.locator(".cmp-upload").inner_text())
    page.screenshot(path=str(SHOTS / "s7-idea-only.png"), full_page=True)
    task7 = save_task(page, "ACCEPT S7 idea only")
    record(s, "Only novelty is enabled",
           [m for m, v in task7["config"].items() if v["enabled"]] == ["novelty"],
           json.dumps({m: v["enabled"] for m, v in task7["config"].items()}))
    novelty7 = task7["config"]["novelty"]
    record(s, "Saved mode remains idea＋Build landscape", novelty7["mode"] == "build" and novelty7["input"] == "idea",
           json.dumps({"mode": novelty7["mode"], "input": novelty7["input"]}, ensure_ascii=False))
    record(s, "Text fields enter task settings unchanged",
           novelty7["idea"]["problem_text"] == idea_problem and novelty7["idea"]["solution_text"] == idea_solution
           and novelty7["domain"] == idea_domain,
           json.dumps(novelty7["idea"], ensure_ascii=False) + " / " + novelty7["domain"])
    record(s, "Task creation needs no file inputs", task7["inputs"] == {}, json.dumps(task7["inputs"], ensure_ascii=False))
    idea_file = DATA / "tasks" / task7["id"] / "materials" / "idea" / "research_idea.md"
    record(s, "idea Text is saved as task material", idea_file.is_file(), str(idea_file))
    idea_text = idea_file.read_text(encoding="utf-8") if idea_file.is_file() else ""
    record(s, "Saved text includes problem, solution, and domain",
           all(part in idea_text for part in (idea_problem, idea_solution, idea_domain)), idea_text[:80])
    reopen_intake(page, task7["id"])
    page.locator('[data-module-field="novelty.idea.problem_text"]').wait_for()
    record(s, "Problem text survives reopening",
           page.locator('[data-module-field="novelty.idea.problem_text"]').input_value() == idea_problem,
           page.locator('[data-module-field="novelty.idea.problem_text"]').input_value())
    record(s, "Solution text survives reopening",
           page.locator('[data-module-field="novelty.idea.solution_text"]').input_value() == idea_solution)
    record(s, "Research area survives reopening",
           page.locator('[data-module-field="novelty.domain"]').input_value() == idea_domain)
    record(s, "Build mode survives reopening",
           page.locator('[data-module-field="novelty.mode"]').input_value() == "build"
           and page.locator('[data-module-field="novelty.input"]').input_value() == "idea")
    page.screenshot(path=str(SHOTS / "s7-idea-reopened.png"), full_page=True)

    s = "S7b idea Text edits trigger repackaging"
    open_composer(page)
    toggle(page, "novelty")
    page.locator('[data-cmp-novelty-input="idea"]').click()
    page.locator('[data-cmp-novelty-mode="build"]').click()
    page.locator('[data-cmp-field="novelty.idea.problem_text"]').fill(idea_problem)
    page.locator('[data-cmp-field="novelty.idea.solution_text"]').fill(idea_solution)
    page.locator('[data-cmp-field="novelty.domain"]').fill(idea_domain)
    package7b = upload_and_scan(page)
    record(s, "Text-only  idea Materials can be uploaded and scanned",
           idea_problem in package_text(package7b, "idea/research_idea.md"),
           package_text(package7b, "idea/research_idea.md")[:60])
    updated_problem = "Revised: prototype collapse in long-tailed classes impairs generalization"
    page.locator('[data-cmp-field="novelty.idea.problem_text"]').fill(updated_problem)
    page.wait_for_function("() => document.querySelector('.cmp-upload')?.dataset.phase === 'stale'")
    record(s, "Edited text is marked for reupload",
           page.locator(".cmp-upload").get_attribute("data-phase") == "stale")
    task7b = save_task(page, "ACCEPT S7b idea text edit")
    text7b = (DATA / "tasks" / task7b["id"] / "materials" / "idea" / "research_idea.md").read_text(encoding="utf-8")
    record(s, "After repackaging, archived idea matches the configuration",
           updated_problem in text7b and idea_problem not in text7b, text7b[:80])
    record(s, "Settings contain the revised text",
           task7b["config"]["novelty"]["idea"]["problem_text"] == updated_problem)

    # ---------- Scenario 8：Import must not overwrite selected modules or modes ----------
    s = "S8 Import retains the selected assessment"
    open_composer(page)
    toggle(page, "effectiveness")
    page.locator('[data-cmp-effectiveness-mode="plan"]').click()
    import_package(page, "full-package.zip")
    record(s, "Import does not enable fidelity", not page.locator('[data-cmp-toggle="fidelity"]').is_checked())
    record(s, "Import does not enable novelty", not page.locator('[data-cmp-toggle="novelty"]').is_checked())
    record(s, "Effectiveness stays enabled", page.locator('[data-cmp-toggle="effectiveness"]').is_checked())
    record(s, "Effectiveness remains in plan mode",
           "is-active" in page.locator('[data-cmp-effectiveness-mode="plan"]').get_attribute("class"),
           page.locator('[data-cmp-effectiveness-mode="plan"]').get_attribute("class"))
    record(s, "Message confirms retained selections",
           "Your selected modules and modes were retained" in page.locator(".cmp-notice").inner_text(),
           page.locator(".cmp-notice").inner_text())
    record(s, "Import fills only matching proposal materials",
           page.locator('.cmp-mat[data-slot="proposal"] .cmp-mat-value code').text_content() == "proposal.md",
           page.locator('.cmp-mat[data-slot="proposal"] .cmp-mat-value code').text_content())
    page.screenshot(path=str(SHOTS / "s8-import-keeps-mode.png"), full_page=True)
    task8 = save_task(page, "ACCEPT S8 import keeps plan")
    record(s, "Saved modules match user selections",
           [m for m, v in task8["config"].items() if v["enabled"]] == ["effectiveness"],
           json.dumps({m: v["enabled"] for m, v in task8["config"].items()}))
    record(s, "Saved mode remains plan", task8["config"]["effectiveness"]["mode"] == "plan")
    record(s, "Submit the proposal without paper or code",
           task8["inputs"] == {"proposal": "proposal.md"}, json.dumps(task8["inputs"], ensure_ascii=False))

    s = "S8b Import retains locally selected materials"
    open_composer(page)
    toggle(page, "effectiveness")
    page.locator('[data-cmp-effectiveness-mode="plan"]').click()
    pick(page, "proposal", "proposal.md", "effectiveness")
    import_package(page, "full-package.zip")
    record(s, "Import does not overwrite the local proposal",
           page.locator('.cmp-mat[data-slot="proposal"] .cmp-mat-value code').text_content() == "proposal/proposal.md",
           page.locator('.cmp-mat[data-slot="proposal"] .cmp-mat-value code').text_content())
    record(s, "Mode remains plan",
           "is-active" in page.locator('[data-cmp-effectiveness-mode="plan"]').get_attribute("class"))
    record(s, "Retained local material requires reupload",
           page.locator(".cmp-upload").get_attribute("data-phase") == "stale",
           page.locator(".cmp-upload").get_attribute("data-phase"))
    task8b = save_task(page, "ACCEPT S8b import keeps local file")
    record(s, "Submit the local proposal path",
           task8b["inputs"] == {"proposal": "proposal/proposal.md"}, json.dumps(task8b["inputs"], ensure_ascii=False))
    materials8b = DATA / "tasks" / task8b["id"] / "materials"
    record(s, "Repackaged task includes imported materials and the local proposal",
           (materials8b / "proposal" / "proposal.md").is_file() and (materials8b / "paper.pdf").is_file(),
           sorted(p.relative_to(materials8b).as_posix() for p in materials8b.rglob("*") if p.is_file()))

    s = "S8c Import retains novelty mode"
    open_composer(page)
    toggle(page, "novelty")
    page.locator('[data-cmp-novelty-input="idea"]').click()
    page.locator('[data-cmp-novelty-mode="build"]').click()
    import_package(page, "full-package.zip")
    record(s, "Novelty remains idea Input",
           "is-active" in page.locator('[data-cmp-novelty-input="idea"]').get_attribute("class"))
    record(s, "Novelty remains in build mode",
           "is-active" in page.locator('[data-cmp-novelty-mode="build"]').get_attribute("class"))
    record(s, "Import does not require an uploaded frozen landscape", page.locator('[data-cmp-pick="space"]').count() == 0)
    record(s, "The other two modules remain unchecked",
           not page.locator('[data-cmp-toggle="fidelity"]').is_checked()
           and not page.locator('[data-cmp-toggle="effectiveness"]').is_checked())

    # ---------- Scenario 9：Replace a shared paper with different contents under the same filename ----------
    s = "S9 Confirm same-name replacement"
    open_composer(page)
    toggle(page, "fidelity")
    toggle(page, "effectiveness")
    pick(page, "paper", "paper.pdf", "fidelity")
    pick(page, "code", "repo-main.zip", "fidelity")
    old_digest = fixture_digest("paper.pdf")
    new_digest = fixture_digest("same-name/paper.pdf")
    record(s, "Fixtures share name and size but differ in content",
           old_digest != new_digest
           and (FIX / "paper.pdf").stat().st_size == (FIX / "same-name" / "paper.pdf").stat().st_size,
           f"{old_digest[:12]} vs {new_digest[:12]}")
    page.locator('.cmp-dir[data-direction="fidelity"] [data-cmp-pick="paper"]').set_input_files(str(FIX / "same-name" / "paper.pdf"))
    page.locator(".cmp-confirm").wait_for()
    affected = page.eval_on_selector_all(".cmp-confirm li", "n => n.map(x => x.textContent)")
    record(s, "Same-name replacement identifies affected modules", len(affected) == 2, affected)
    record(s, "Message explains the content difference",
           "Same filename" in page.locator(".cmp-confirm").inner_text(),
           page.locator(".cmp-confirm").inner_text())
    page.wait_for_timeout(300)
    page.screenshot(path=str(SHOTS / "s9-same-name-confirm.png"))
    page.locator('[data-cmp-action="cancel-replace"]').click()
    page.wait_for_function("() => !document.querySelector('.cmp-confirm')")
    record(s, "Cancellation retains the original paper in both modules", paper_names(page) == ["paper.pdf"] * 2, paper_names(page))
    package9a = upload_and_scan(page)
    record(s, "Cancellation retains old archive contents",
           package_digest(package9a, "paper/paper.pdf") == old_digest,
           package_digest(package9a, "paper/paper.pdf")[:12])
    record(s, "Cancellation leaves only one archived paper",
           [p for p in package_paths(package9a) if p.lower().endswith(".pdf")] == ["paper/paper.pdf"])
    page.locator('.cmp-dir[data-direction="fidelity"] [data-cmp-pick="paper"]').set_input_files(str(FIX / "same-name" / "paper.pdf"))
    page.locator(".cmp-confirm").wait_for()
    page.locator('[data-cmp-action="confirm-replace"]').click()
    page.wait_for_function("() => document.querySelector('.cmp-upload')?.dataset.phase === 'stale'")
    package9b = upload_and_scan(page)
    record(s, "Confirmation replaces archived contents",
           package_digest(package9b, "paper/paper.pdf") == new_digest,
           package_digest(package9b, "paper/paper.pdf")[:12])
    record(s, "Confirmation still leaves one archived paper",
           [p for p in package_paths(package9b) if p.lower().endswith(".pdf")] == ["paper/paper.pdf"])
    page.locator('.cmp-dir[data-direction="effectiveness"] [data-cmp-pick="paper"]').set_input_files(str(FIX / "same-name" / "paper.pdf"))
    page.wait_for_function("() => document.querySelector('.cmp-upload')?.dataset.phase === 'stale'")
    record(s, "Identical contents need no repeated confirmation", page.locator(".cmp-confirm").count() == 0)
    task9 = save_task(page, "ACCEPT S9 same-name replace")
    record(s, "Both modules reference one paper path",
           task9["inputs"]["paper"] == "paper/paper.pdf", json.dumps(task9["inputs"], ensure_ascii=False))
    record(s, "Task material contains the confirmed replacement",
           hashlib.sha256((DATA / "tasks" / task9["id"] / "materials" / "paper" / "paper.pdf").read_bytes()).hexdigest() == new_digest)

    # ---------- Scenario 6：Layout and runtime ----------
    s = "S6 Layout and runtime"
    open_composer(page)
    toggle(page, "fidelity")
    toggle(page, "effectiveness")
    toggle(page, "novelty")
    page.locator('[data-cmp-novelty-input="idea"]').click()
    page.locator('[data-cmp-novelty-mode="build"]').click()
    record(s, "idea Mode-specific fields are displayed",
           page.locator('[data-cmp-field="novelty.idea.problem_text"]').count() == 1
           and page.locator('[data-cmp-field="novelty.domain"]').count() == 1)
    record(s, "Build mode needs no uploaded frozen landscape", page.locator('[data-cmp-pick="space"]').count() == 0)
    record(s, "Task creation hides historical-run reuse sources",
           "Landscape built in this task" not in page.locator(".composer-page").inner_text())
    record(s, "Progress indicator reflects selected modules",
           "3 / 3  dimensions" in page.locator(".cmp-flow").inner_text(),
           page.locator(".cmp-flow").inner_text())
    page.locator('[data-cmp-field="novelty.idea.problem_text"]').fill("How can few-shot classification generalization improve?")
    page.locator('[data-cmp-field="novelty.idea.solution_text"]').fill("Use an encoder, classifier, and contrastive loss")
    page.locator('[data-cmp-field="novelty.domain"]').fill("Few-shot image classification")
    page.wait_for_timeout(150)
    record(s, "Completed build settings produce no missing-material error",
           "Missing research idea" not in page.locator('.cmp-dir[data-direction="novelty"]').inner_text())
    record(s, "Input retains focus after editing",
           page.evaluate("() => document.activeElement?.dataset?.cmpField") == "novelty.domain",
           page.evaluate("() => document.activeElement?.dataset?.cmpField"))
    record(s, "Progress indicator reflects ready materials",
           "1 / 3  ready" in page.locator(".cmp-flow").inner_text(),
           page.locator(".cmp-flow").inner_text())
    page.screenshot(path=str(SHOTS / "s6-desktop-idea-build.png"), full_page=True)

    desktop = page.evaluate("""() => {
        const grid = document.querySelector('.composer-grid');
        const rail = document.querySelector('.composer-rail');
        return {
            columns: getComputedStyle(grid).gridTemplateColumns,
            railPosition: getComputedStyle(rail).position,
            overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
        };
    }""")
    record(s, "Desktop layout has two columns and a sticky sidebar", len(desktop["columns"].split()) == 2 and desktop["railPosition"] == "sticky", desktop)
    record(s, "Desktop has no horizontal overflow", desktop["overflow"] <= 0, desktop["overflow"])

    mobile = browser.new_context(viewport={"width": 390, "height": 844}, is_mobile=True, has_touch=True)
    mpage = mobile.new_page()
    mpage.on("pageerror", lambda exc: page_errors.append(f"mobile: {exc}"))
    open_composer(mpage)
    toggle(mpage, "fidelity")
    toggle(mpage, "effectiveness")
    toggle(mpage, "novelty")
    pick(mpage, "paper", "paper.pdf", "fidelity")
    record(s, "Mobile view shares the same paper across three modules", paper_names(mpage) == ["paper.pdf"] * 3, paper_names(mpage))
    mpage.locator('.cmp-dir[data-direction="fidelity"] [data-cmp-pick="paper"]').set_input_files(str(FIX / "same-name" / "paper.pdf"))
    mpage.locator(".cmp-confirm").wait_for()
    mpage.wait_for_timeout(300)
    dialog = mpage.evaluate("""() => {
        const box = document.querySelector('.cmp-confirm').getBoundingClientRect();
        const clipped = [...document.querySelectorAll('.cmp-confirm, .cmp-confirm p, .cmp-confirm li, .cmp-confirm-actions')]
            .filter(el => el.scrollWidth > el.clientWidth + 1).map(el => el.className);
        return {left: box.left, right: box.right, top: box.top, bottom: box.bottom,
                width: innerWidth, height: innerHeight, clipped};
    }""")
    record(s, "Mobile replacement confirmation is fully visible",
           dialog["left"] >= 0 and dialog["right"] <= dialog["width"]
           and dialog["top"] >= 0 and dialog["bottom"] <= dialog["height"] and not dialog["clipped"], dialog)
    mpage.screenshot(path=str(SHOTS / "s9-mobile-confirm.png"))
    mpage.locator('[data-cmp-action="cancel-replace"]').click()
    mpage.wait_for_function("() => !document.querySelector('.cmp-confirm')")
    record(s, "Mobile cancellation preserves the original shared paper", paper_names(mpage) == ["paper.pdf"] * 3, paper_names(mpage))
    layout = mpage.evaluate("""() => {
        const grid = document.querySelector('.composer-grid');
        const clipped = [...document.querySelectorAll('.cmp-mat, .cmp-dir, .cmp-card, .cmp-segment, .cmp-flow, .cmp-flow li')]
            .filter(el => el.scrollWidth > el.clientWidth + 1)
            .map(el => el.className);
        return {
            columns: getComputedStyle(grid).gridTemplateColumns,
            overflow: document.documentElement.scrollWidth - document.documentElement.clientWidth,
            clipped,
        };
    }""")
    record(s, "Mobile layout uses one column", len(layout["columns"].split()) == 1, layout["columns"])
    record(s, "Mobile has no horizontal overflow", layout["overflow"] <= 0, layout["overflow"])
    record(s, "Mobile content is not clipped", not layout["clipped"], layout["clipped"])
    mpage.screenshot(path=str(SHOTS / "s6-mobile.png"), full_page=True)
    mobile.close()

    record(s, "No page runtime errors throughout the flow", not page_errors, page_errors[:5])
    context.close()
    return {
        "tasks": {"S1": task1["id"], "S2": task2["id"], "S3": task3["id"], "S3b": task3b["id"],
                  "S5": task5["id"], "S5b": task5b["id"], "S5c": task5c["id"],
                  "S7": task7["id"], "S7b": task7b["id"], "S8": task8["id"], "S8b": task8b["id"], "S9": task9["id"]},
        "packages": {"S2": package2, "S3": package3, "S7b": package7b, "S9-cancel": package9a, "S9-confirm": package9b},
    }


def main():
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel="msedge", headless=True)
        try:
            extra = run(browser)
        finally:
            browser.close()
    failed = [r for r in results if not r["ok"]]
    summary = {"passed": len(results) - len(failed), "total": len(results),
               "page_errors": page_errors, "results": results, **extra}
    (HERE / "acceptance-results.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{summary['passed']}/{summary['total']} passed")
    print("tasks:", json.dumps(extra["tasks"], ensure_ascii=False))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())