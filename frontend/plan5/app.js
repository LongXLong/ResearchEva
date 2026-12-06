import { defaults, labels, statusLabel, configFields, inputFields, runPanel, fidelityResult, effectivenessResult, noveltyResult, unifiedView, configOverview, compositeScoreView } from "./modules.js";
import { evaluation, evidence, researchSpace, stageTabs } from "./data.js";
import { apiBase, controlEvaluation, deleteEvaluation, getEvaluation, getRunDetail, getTaskMaterials, attachTaskMaterials, saveTaskConfiguration, startModule, resumeModuleRun, validateTaskSpace, getEvaluationProgress, getRuntimeReadiness, getTaskReadiness, listEvaluations, startSavedEvaluation, uploadPackage, listCompositeScores, getCompositeScore, startCompositeScore, addApplicability } from "./api.js";
import { composerPage, createComposer, initComposer, setModelSettings } from "./composer.js";
import { initModelSettings, loadModelSettings, modelSettingsPage } from "./model-settings.js";

const resumeTaskId = localStorage.getItem("research-eva-active-task");
const state = { page: "home", stage: "intake", tab: "Retrieval and extraction", evidence: 0, isRunning: false, isConnecting: false, backendStatus: "", backendStage: "", backendTab: "", tabStates: {}, followBackend: true, progressTimer: null, apiTaskId: "", backendReport: null, insights: null, noveltySpace: null, composer: null, tasks: [], tasksLoaded: false, liveEvents: [{ text: "Waiting for an assessment task", time: "--:--:--" }], taskNavSeq: 0, runDetails: {}, runDetailVersions: {}, runDetailErrors: {}, runDetailSeq: {}, detailInFlight: {}, scoreState: { records: [], detail: null, selected: "", error: "", model: "", sources: {} }, scoreTimer: null };
const app = document.querySelector("#app");
const toast = document.querySelector("#toast");
const stageText = { intake: "Identify and normalize research text, algorithm descriptions, code, and experimental materials.", novelty: "Organize research elements and their relations into a reference landscape for interpretable novelty assessment.", fidelity: "Reconstruct the paper and code algorithms to identify step-level mappings and implementation discrepancies.", effectiveness: "Design experiments, baselines, ablations, and key conditions around the research claims.", report: "Review each dimension and its evidence separately; compute a composite score when all three have formal scores." };

function toastMessage(message) {
  const queue = toastMessage.queue || (toastMessage.queue = []);
  queue.push(message);
  if (toastMessage.visible) return;
  const showNext = () => {
    const next = queue.shift();
    if (!next) { toastMessage.visible = false; return; }
    toastMessage.visible = true;
    toast.textContent = next;
    toast.classList.add("show");
    setTimeout(() => { toast.classList.remove("show"); setTimeout(showNext, 160); }, 2400);
  };
  showNext();
}
function icon(text) { return `<span class="icon" aria-hidden="true">${text}</span>`; }
function statusClass(status) { return { completed: "done", partial: "active", prepared: "done", partially_ready: "done", skipped: "done", active: "active", running: "active", cancelling: "active", queued: "queued", draft: "queued", paused: "queued", interrupted: "queued", needs_attention: "queued", blocked: "queued", failed: "queued", cancelled: "queued" }[status] || "queued"; }

function moduleById(id) { return evaluation.modules.find((module) => module.id === id); }
function clock() { return new Intl.DateTimeFormat("en-US", { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false }).format(new Date()); }
function addLiveEvent(text) { state.liveEvents.unshift({ text, time: clock() }); state.liveEvents = state.liveEvents.slice(0, 4); }
function currentLiveMessage() { if (state.apiTaskId) return escapeMarkup(state.runError || `${state.actualStage || "Waiting to start"} · ${state.liveEvents[0]?.text || "No events yet"}`); const currentEvent = state.liveEvents.find((event) => event.stage === state.backendStage && event.tab === state.backendTab); return displayEventText(currentEvent?.text || state.liveEvents[0]?.text || "The assessment workflow is ready"); }
function toUiStatus(status) { if (["planned","completed_with_issues","partial"].includes(status)) return status; return { active: "active", running: "active", cancelling: "active", queued: "queued", completed: "completed", prepared: "completed", partially_ready: "completed", skipped: "skipped", blocked: "blocked", failed: "failed", paused: "paused", interrupted: "interrupted", needs_attention: "queued", cancelled: "cancelled" }[status] || "queued"; }
function toUiTaskStatus(status) { return { draft: "Not started", queued: "Waiting to run", running: "In progress", cancelling: "Cancelling", paused: "Paused", interrupted: "Run interrupted", completed: "Completed", completed_with_issues: "Workflow finished; review needed", cancelled: "Cancelled", failed: "Run failed", needs_attention: "Review needed", partially_ready: "Partially ready", prepared: "Prepared" }[status] || "Unknown status"; }
function moduleStatusLabel(status) { if (["planned","completed_with_issues","draft","blocked","partial"].includes(status)) return statusLabel(status); return { completed: "Completed", active: "In progress", running: "In progress", cancelling: "Cancelling", queued: "Waiting to run", draft: "Not started", paused: "Paused", interrupted: "Run interrupted", cancelled: "Cancelled", prepared: "Prepared", partially_ready: "Partially ready", needs_attention: "Review needed", skipped: "Not run in this round", blocked: "Blocked", failed: "Execution failed" }[status] || "Unknown status"; }
function displayFidelityScore(value) { const score = Number(value); return Number.isFinite(score) ? (score <= 1 ? score * 100 : score).toFixed(1) : "Not generated"; }
function displayTime(value) { const date = new Date(value); return Number.isNaN(date.valueOf()) ? value : date.toLocaleTimeString("en-US", { hour12: false }); }
function displayModuleDetail(module) {
  if (state.apiTaskId) return escapeMarkup(module.detail || "Waiting for module start");
  const data = state.insights;
  if (module.id === "novelty") {
    const counts = data?.novelty?.counts || {};
    return module.status === "completed" ? `Created ${counts.problem_leaves || 0} problem-paper leaves, , ${counts.solution_leaves || 0} solution-paper leaves, and ${counts.contribution_edges || 0} contribution edges.` : "Paper contributions will be extracted to construct the two taxonomies and their relations.";
  }
  if (module.id === "fidelity") {
    const fidelity = data?.fidelity;
    return module.status === "completed" ? `${fidelity?.display_verdict || "Step-alignment findings generated"}, Mapping score${displayFidelityScore(fidelity?.score)}%.` : "Check whether the code implements the algorithm described in the paper.";
  }
  if (module.id === "effectiveness") {
    const health = data?.effectiveness?.health || {};
    return module.status === "completed" ? `Completed ${health.executed_runs || 0} validation runs, yielding ${health.valid_results || 0} valid results.` : "Check the environment, validation plan, and experimental results.";
  }
  if (module.id === "report") return module.status === "completed" ? "Fidelity findings, evidence, and recommendations have been archived." : "An overall assessment will be generated after all modules finish.";
  return presentationText(module.detail) || "Waiting for the assessment to progress.";
}
function taskRow(task) { return { id: task.id, name: task.name || "Untitled assessment", label: toUiTaskStatus(task.status), createdAt: displayTime(task.createdAt), progress: Number.parseInt(task.progress, 10) || 0, indeterminate: ["queued", "running"].includes(task.status), status: task.status, currentStage: task.currentStage || "intake", currentTab: task.currentTab || "Material inventory" }; }
function syncTask(task) { const row = taskRow(task); const index = state.tasks.findIndex((item) => item.id === row.id); if (index >= 0) state.tasks[index] = row; else state.tasks.unshift(row); }
function runSignature(run) {
  return [run?.status, run?.updated, run?.stage, run?.report_available, run?.build_status, run?.evaluation_status].join("|");
}
function resetRunCache() {
  state.runDetails = {};
  state.runDetailVersions = {};
  state.runDetailErrors = {};
  state.runDetailSeq = {};
  state.detailInFlight = {};
}
function seedRunDetails(runs = []) {
  runs.forEach((run) => {
    if (!run?.id) return;
    state.runDetails[run.id] = run;
    state.runDetailVersions[run.id] = runSignature(run);
    delete state.runDetailErrors[run.id];
  });
}
function mergeRunIntoTaskView(run) {
  if (!state.taskView || !run?.id) return;
  const runs = [...(state.taskView.runs || [])];
  const index = runs.findIndex((item) => item.id === run.id);
  if (index >= 0) runs[index] = { ...runs[index], ...run };
  else runs.push(run);
  runs.sort((a, b) => String(b.created || "").localeCompare(String(a.created || "")));
  state.taskView = { ...state.taskView, runs };
}
function mergeRunDescriptors(descriptors = []) {
  if (!state.taskView) return;
  const runs = [...(state.taskView.runs || [])];
  descriptors.forEach((descriptor) => {
    const index = runs.findIndex((item) => item.id === descriptor.id);
    if (index >= 0) runs[index] = { ...runs[index], ...descriptor };
    else runs.push({ ...descriptor });
  });
  runs.sort((a, b) => String(b.created || "").localeCompare(String(a.created || "")));
  state.taskView = { ...state.taskView, runs };
  if (state.lightProgress?.latest) state.taskView.latest = { ...state.lightProgress.latest };
}
function selectedRunId(module) {
  const runs = (state.taskView?.runs || []).filter((run) => run.module === module);
  const selected = (state.runSelections || {})[module];
  return runs.find((run) => run.id === selected)?.id || runs[0]?.id || null;
}
function shouldRenderRun(runId) {
  const run = (state.taskView?.runs || []).find((item) => item.id === runId);
  return Boolean(run && selectedRunId(run.module) === runId);
}
async function ensureRunDetail(taskId, runId, options = {}) {
  if (!taskId || !runId) return null;
  const force = options.force === true;
  const nav = state.taskNavSeq;
  const descriptor = (state.taskView?.runs || []).find((run) => run.id === runId);
  const signature = runSignature(descriptor || {});
  if (!force && state.runDetails[runId] && state.runDetailVersions[runId] === signature) {
    mergeRunIntoTaskView(state.runDetails[runId]);
    return state.runDetails[runId];
  }
  if (!force && state.detailInFlight[runId]) return state.detailInFlight[runId];
  const seq = (state.runDetailSeq[runId] || 0) + 1;
  state.runDetailSeq[runId] = seq;
  let promise;
  promise = getRunDetail(taskId, runId).then((detail) => {
    if (state.apiTaskId !== taskId || state.taskNavSeq !== nav || state.runDetailSeq[runId] !== seq) return null;
    state.runDetails[runId] = detail;
    state.runDetailVersions[runId] = runSignature(detail);
    delete state.runDetailErrors[runId];
    const cached = (state.taskView?.runs || []).find((run) => run.id === runId);
    mergeRunIntoTaskView({ ...(cached || {}), ...detail, detail_error: "" });
    if (shouldRenderRun(runId)) render();
    return detail;
  }).catch((error) => {
    if (state.apiTaskId !== taskId || state.taskNavSeq !== nav || state.runDetailSeq[runId] !== seq) return null;
    const message = error?.message || "Could not load this run";
    state.runDetailErrors[runId] = message;
    state.runDetailVersions[runId] = signature;
    const cached = (state.taskView?.runs || []).find((run) => run.id === runId);
    if (cached) mergeRunIntoTaskView({ ...cached, detail_error: message });
    if (shouldRenderRun(runId)) render();
    return null;
  }).finally(() => {
    if (state.detailInFlight[runId] === promise) delete state.detailInFlight[runId];
  });
  state.detailInFlight[runId] = promise;
  return promise;
}
function ensureSelectedRunDetail(options = {}) {
  if (!state.apiTaskId || !["fidelity", "effectiveness", "novelty"].includes(state.stage)) return;
  const runId = selectedRunId(state.stage);
  if (runId) void ensureRunDetail(state.apiTaskId, runId, options);
}
function applyTaskView(view) {
  state.apiTaskId = view.id;
  evaluation.id = view.id;
  evaluation.name = view.name || "Untitled assessment";
  evaluation.createdAt = displayTime(view.createdAt);
  state.taskView = view;
  state.backendReport = view.report || null;
  state.taskInputs = view.inputs;
  seedRunDetails(view.runs || []);
  applyBackendProgress(view);
}
function applyBackendProgress(payload, options = {}) {
  const light = options.light === true;
  if (!light || !state.taskView || state.taskView.id !== payload.id) {
    state.taskView = payload;
  } else {
    state.taskView = {
      ...state.taskView,
      status: payload.status,
      updatedAt: payload.updatedAt,
      progress: payload.progress,
      modules: payload.modules || state.taskView.modules,
      ...(payload.latest ? { latest: payload.latest } : {}),
      ...(payload.report ? { report: payload.report } : {}),
    };
  }
  state.lightProgress = payload;
  state.backendStatus = payload.status;
  state.backendStage = payload.currentStage;
  state.backendTab = payload.currentTab;
  state.actualStage = payload.stageName || "";
  state.progressIndeterminate = payload.progressIndeterminate;
  state.runError = payload.error || "";
  state.tabStates = payload.tabStates || state.tabStates || {};
  evaluation.status = toUiTaskStatus(payload.status);
  evaluation.progress = payload.progress;
  if (payload.snapshot) {
    state.insights = payload.snapshot.insights || null;
    state.noveltySpace = payload.snapshot.noveltySpace?.ready ? payload.snapshot.noveltySpace : null;
  }
  if (!light && payload.report) state.backendReport = payload.report;
  if (state.followBackend && stageTabs[payload.currentStage]) {
    state.stage = payload.currentStage;
    state.tab = stageTabs[state.stage].includes(payload.currentTab) ? payload.currentTab : stageTabs[state.stage][0];
  }
  (payload.modules || []).forEach((remote) => {
    const local = moduleById(remote.id);
    const incomplete = ["active", "running", "cancelling", "paused"].includes(remote.status);
    const status = !payload.config && ["interrupted", "cancelled", "failed"].includes(payload.status) && incomplete ? payload.status : remote.status;
    if (local) Object.assign(local, { status: toUiStatus(status), detail: remote.detail, name: remote.name || local.name });
  });
  state.liveEvents = (payload.events || []).map((event) => ({ text: event.text, time: displayTime(event.time), stage: event.stage, tab: event.tab }));
  syncTask({ id: evaluation.id, name: evaluation.name, status: payload.status, progress: evaluation.progress, createdAt: evaluation.createdAt });
  if (payload.error) addLiveEvent(payload.error);
}
async function loadEvaluations() {
  try {
    const response = await listEvaluations();
    state.tasks = response.items.map(taskRow);
    state.tasksLoaded = true;
    render();
  } catch (error) {
    state.tasksLoaded = true;
    render();
  }
}
function scheduleScorePoll() {
  clearTimeout(state.scoreTimer);
  const taskId = state.apiTaskId;
  const active = (state.scoreState.records || []).some((record) => ["queued", "running"].includes(record.status));
  if (!taskId || !active) return;
  state.scoreTimer = setTimeout(() => { if (state.apiTaskId === taskId) void loadCompositeScores(taskId); }, 1500);
}
async function loadCompositeScores(taskId, options = {}) {
  if (!taskId) return;
  try {
    const payload = await listCompositeScores(taskId);
    if (state.apiTaskId !== taskId) return;
    state.scoreState.records = payload.items || [];
    const preferred = options.select || state.scoreState.selected;
    const record = state.scoreState.records.find((item) => item.id === preferred) || state.scoreState.records[0] || null;
    state.scoreState.selected = record?.id || "";
    state.scoreState.detail = record ? await getCompositeScore(taskId, record.id) : null;
    state.scoreState.error = "";
  } catch (error) {
    state.scoreState.error = error.message;
  }
  if (options.render !== false) render();
  scheduleScorePoll();
}
async function submitCompositeScore(reEvaluate) {
  const sourceRuns = {};
  for (const module of ["fidelity", "effectiveness", "novelty"]) {
    const select = document.querySelector(`[data-score-source="${module}"]`);
    sourceRuns[module] = select?.value || "";
  }
  if (Object.values(sourceRuns).some((value) => !value)) { toastMessage("Select a source run for each of the three modules first."); return; }
  const modelInput = document.querySelector("[data-score-model]");
  const body = {
    source_runs: sourceRuns,
    novelty: { model: modelInput?.value?.trim() || "" },
    re_evaluate: Boolean(reEvaluate),
  };
  try {
    const response = await startCompositeScore(state.apiTaskId, body);
    toastMessage(response.reused ? "The inputs and configuration match an existing score; that record has been reused." : "Composite scoring has started in the background.");
    await loadCompositeScores(state.apiTaskId, { select: response.record?.id });
  } catch (error) {
    toastMessage(error.message);
  }
}
async function saveApplicabilityFrom(button) {
  const container = button.closest("[data-applicability-requirement]");
  const requirementId = container?.dataset.applicabilityRequirement || button.dataset.saveApplicability;
  const run = document.querySelector('[data-score-source="effectiveness"]')?.value || "";
  const body = {
    source_run_id: run,
    requirement_id: requirementId,
    decision: container.querySelector("[data-applicability-decision]")?.value || "included",
    reason: container.querySelector("[data-applicability-reason]")?.value?.trim() || "",
    evidence: container.querySelector("[data-applicability-evidence]")?.value?.trim() || "",
    reviewer: container.querySelector("[data-applicability-reviewer]")?.value?.trim() || "",
  };
  try {
    await addApplicability(state.apiTaskId, body);
    toastMessage("The applicability review was saved separately. Original module results are unchanged. Rescoring will use a new snapshot.");
    await loadCompositeScores(state.apiTaskId);
  } catch (error) {
    toastMessage(error.message);
  }
}
async function openTask(taskId) {
  const nav = ++state.taskNavSeq;
  clearInterval(state.progressTimer);
  try {
    const [view, progress, materials] = await Promise.all([getEvaluation(taskId), getEvaluationProgress(taskId), getTaskMaterials(taskId)]);
    if (nav !== state.taskNavSeq) return;
    resetRunCache();
    state.taskMaterials = materials;
    state.draftConfig = structuredClone(view.config || { ...defaults(), effectiveness: {enabled:false,mode:"paper"} });
    state.draftInputs = {...view.inputs};
    const saved = JSON.parse(localStorage.getItem(`research-eva-view:${taskId}`) || "null");
    state.runSelections = saved?.runs || {};
    state.noveltySpace = null;
    state.insights = null;
    state.isRunning = ["queued", "running", "cancelling"].includes(view.status);
    state.page = "workspace";
    if (["completed", "completed_with_issues", "cancelled", "failed"].includes(view.status) && view.report && !view.config) {
      state.followBackend = false;
      state.stage = "report";
      state.tab = "Overall assessment";
    } else {
      state.followBackend = true;
    }
    applyTaskView(view);
    if (state.scoreState.taskId !== taskId) {
      state.scoreState = { taskId, records: [], detail: null, selected: "", error: "", model: "", sources: {} };
      clearTimeout(state.scoreTimer);
    }
    applyBackendProgress(progress, { light: true });
    mergeRunDescriptors(progress.runs || []);
    if (saved?.stage && stageTabs[saved.stage]) { state.stage=saved.stage; state.tab=saved.tab || stageTabs[saved.stage][0]; state.followBackend=false; }
    render();
    ensureSelectedRunDetail({ renderOnSuccess: false });
    void loadCompositeScores(taskId);
    if (state.isRunning) state.progressTimer = setInterval(refreshBackendProgress, 1200);
  } catch (error) {
    if (nav !== state.taskNavSeq) return;
    console.error("openTask failed", error);
    toastMessage(error.message);
  }
}
async function refreshBackendProgress() {
  const taskId = state.apiTaskId;
  const nav = state.taskNavSeq;
  if (!taskId) return;
  try {
    const payload = await getEvaluationProgress(taskId);
    if (state.apiTaskId !== taskId || state.taskNavSeq !== nav) return;
    const prevStage = state.backendStage, prevTab = state.backendTab;
    const prevModules = JSON.stringify((state.taskView?.modules || []).map((module) => [module.id, module.status, module.detail]));
    const prevReport = JSON.stringify(state.taskView?.report || {});
    applyBackendProgress(payload, { light: true });
    mergeRunDescriptors(payload.runs || []);
    (payload.runs || []).forEach((descriptor) => {
      const signature = runSignature(descriptor);
      if (signature !== state.runDetailVersions[descriptor.id]) {
        delete state.runDetailErrors[descriptor.id];
        if (!state.detailInFlight[descriptor.id]) void ensureRunDetail(taskId, descriptor.id, { renderOnSuccess: false });
      }
    });
    const moduleChanged = JSON.stringify((state.taskView?.modules || []).map((module) => [module.id, module.status, module.detail])) !== prevModules;
    const reportChanged = JSON.stringify(state.taskView?.report || {}) !== prevReport;
    state.isRunning = ["queued", "running", "cancelling"].includes(payload.status);
    if (!state.isRunning) {
      clearInterval(state.progressTimer);
      const view = await getEvaluation(taskId);
      if (state.apiTaskId !== taskId || state.taskNavSeq !== nav) return;
      applyTaskView(view);
      state.isRunning = ["queued", "running", "cancelling"].includes(view.status);
      render();
      return;
    }
    const structureChanged = prevStage !== payload.currentStage || prevTab !== payload.currentTab;
    if (structureChanged || moduleChanged || reportChanged) { render(); return; }
    // Lightweight partial update — progress bar, module dots, live events
    const bar = document.querySelector(".mini-progress i");
    if (bar) bar.style.width = `${evaluation.progress}%`;
    const pct = document.querySelector(".task-card strong");
    if (pct) pct.textContent = `${state.progressIndeterminate ? "Stage in progress" : `${evaluation.progress}% Complete`}`;
    const overallPct = document.querySelector(".overall b");
    if (overallPct) overallPct.innerHTML = `${state.progressIndeterminate ? "—" : evaluation.progress}<small>${state.progressIndeterminate ? "Stage progress" : "%"}</small>`;
    const overallMsg = document.querySelector(".overall p");
    if (overallMsg) overallMsg.textContent = currentLiveMessage();
    const feed = document.querySelector(".live-feed .live-events");
    if (feed) feed.innerHTML = state.liveEvents.map((e) => `<div class="live-event"><i></i><div>${displayEventText(e.text)}<small>${e.time}</small></div></div>`).join("");
    const liveCopy = document.querySelector(".live-run-copy b");
    if (liveCopy) liveCopy.textContent = currentLiveMessage();
    document.querySelectorAll(".stage-dot").forEach((dot) => { const moduleId = dot.closest("[data-stage]")?.dataset.stage; if (moduleId) { const m = moduleById(moduleId); if (m) { dot.className = `stage-dot ${statusClass(m.status)}`; const txt = m.status === "skipped" ? "—" : m.status === "completed" ? "✓" : m.status === "failed" || m.status === "blocked" ? "!" : m.number; dot.textContent = txt; } } });
  } catch (error) {
    if (state.apiTaskId !== taskId || state.taskNavSeq !== nav) return;
    clearInterval(state.progressTimer);
    state.isRunning = false;
    state.backendStatus = "";
    state.liveEvents.unshift({ text: "The local assessment service disconnected. Progress synchronization is paused.", time: clock() });
    state.liveEvents = state.liveEvents.slice(0, 6);
    toastMessage("Progress synchronization was interrupted. Refresh the page shortly.");
    render();
  }
}
async function controlBackendTask(action) {
  if (!state.apiTaskId) return;
  try {
    await controlEvaluation(state.apiTaskId, action);
    await refreshBackendProgress();
  } catch (error) {
    state.backendStatus = "";
    state.isRunning = false;
    clearInterval(state.progressTimer);
    toastMessage("The task operation did not complete. Try again shortly.");
    render();
  }
}
async function deleteTask(taskId) {
  if (!window.confirm("Deleting this task removes its outputs, reports, and material copies. Continue?")) return;
  try {
    await deleteEvaluation(taskId);
    state.tasks = state.tasks.filter((task) => task.id !== taskId);
    if (state.apiTaskId === taskId) {
      clearInterval(state.progressTimer);
      state.apiTaskId = "";
      state.backendReport = null;
      state.insights = null;
      state.noveltySpace = null;
      state.backendStatus = "";
      state.backendStage = "";
      state.backendTab = "";
      state.isRunning = false;
    }
    state.page = "history";
    toastMessage("The task and its associated data were deleted.");
    render();
  } catch (error) {
    toastMessage(error.message);
  }
}
function openComposer() {
  state.taskNavSeq += 1;
  clearInterval(state.progressTimer);
  state.composer = createComposer();
  state.page = "setup";
  render();
  window.scrollTo({ top: 0, behavior: "smooth" });
  getRuntimeReadiness().then((runtime) => {
    if (state.page !== "setup" || !state.composer) return;
    state.composer.runtime = runtime;
    render();
  }).catch(() => {});
  loadModelSettings().then((data) => {
    if (state.page !== "setup" || !state.composer) return;
    setModelSettings(state.composer, data);
    render();
  });
}

initModelSettings({
  render,
  toast: toastMessage,
  reloadTaskViews: () => { if (state.apiTaskId && state.page === "workspace") refreshBackendProgress(); },
});

initComposer({
  composer: () => (state.page === "setup" ? state.composer : null),
  render,
  toast: toastMessage,
  onSaved: (task) => {
    syncTask(task);
    state.composer = null;
    state.page = "history";
    render();
    toastMessage("The task was saved. Each assessment dimension can be started separately.");
  },
  onLaunched: async (task, result) => {
    const started = (result.start_results?.started || []).map((item) => labels[item.module] || item.module);
    const skipped = (result.start_results?.skipped || []).map((item) => `${labels[item.module] || item.module}: ${item.reason}`);
    state.composer = null;
    syncTask(task);
    await openTask(task.id);
    toastMessage(started.length || skipped.length ? `Started: ${started.join(", ") || "None"}; Skipped: ${skipped.join("; ") || "None"}` : "The task was created, but no dimension is ready to start.");
  },
});
async function startDraftTask(taskId) {
  try {
    const result=await startSavedEvaluation(taskId);
    const started=(result.start_results?.started||[]).map(x=>labels[x.module]||x.module);
    const skipped=(result.start_results?.skipped||[]).map(x=>`${labels[x.module]||x.module}: ${x.reason}`);
    if (started.length||skipped.length) toastMessage(`Started: ${started.join(', ')||'None'}; Skipped: ${skipped.join('; ')||'None'}`);
    await openTask(taskId);
  } catch (error) {
    toastMessage(error.message);
  }
}
function header() {
  const pages = [["home", "Home"], ["workspace", "Assessment workspace"], ["history", "Task center"]];
  const runtimeLabel = state.apiTaskId ? `Assessment task ${state.isRunning ? "Running" : "Archived"}` : "No assessment selected";
  const create = state.page === "setup" ? "" : `<button class="top-create" data-action="upload"><span aria-hidden="true">+</span>Create assessment</button>`;
  const models = state.page === "models" || state.page === "setup" ? "" : '<button class="top-models" data-page="models">Model connections</button>';
  return `<header class="topbar"><button class="brand" data-page="home"><span class="brand-mark">R</span><span><b>ResearchEva</b><small>Evidence-based assessment of automated research artifacts</small></span></button><nav class="main-nav">${pages.map(([id, label]) => `<button class="${state.page === id ? "active" : ""}" data-page="${id}">${label}</button>`).join("")}</nav><div class="top-actions">${create}${models}<span class="runtime"><i></i>${runtimeLabel}</span><button class="avatar" aria-label="Research team account">ZT</button></div></header>`;

}

function mobileNavigation() {
  const pages = [["home", "Home", "⌂"], ["workspace", "Workspace", "◫"], ["history", "Tasks", "≡"]];
  return `<nav class="mobile-nav" aria-label="Mobile navigation">${pages.map(([id, label, symbol]) => `<button class="${state.page === id ? "active" : ""}" data-page="${id}"><span>${symbol}</span>${label}</button>`).join("")}</nav>`;
}

function inputSelectionOptions(paths, selectedPath, emptyLabel) {
  const options = paths.map((path) => `<option value="${escapeMarkup(path)}" ${path === selectedPath ? "selected" : ""}>${escapeMarkup(path === "." ? "Artifact package root" : path)}</option>`).join("");
  return `<option value="" ${selectedPath ? "" : "selected"}>${emptyLabel}</option>${options}`;
}

function setupPage() {
  state.composer ||= createComposer();
  return composerPage(state.composer);
}

function home() {
  const modules = [["01", "Idea Novelty Assessment", "Construct a Research Landscape, match related approaches, and examine contribution links to explain novelty judgments.", "Research Landscape and novelty findings"], ["02", "Code Fidelity Assessment", "Reconstruct the proposed algorithm and its code implementation to identify alignment and discrepancies.", "Alignment records and discrepancies"], ["03", "Idea Effectiveness Assessment", "Design main experiments, baselines, ablations, and key conditions around the research claims.", "Validation plan and conditions"]];
  const recent = state.tasks.slice(0, 3);
  const activeTask = state.apiTaskId ? state.tasks.find((task) => task.id === state.apiTaskId) : null;
  const brief = activeTask ? `<span>Selected task</span><b>${escapeMarkup(activeTask.name)}</b><p>Current status: ${escapeMarkup(activeTask.label)}. Open the workspace to inspect progress, evidence, and module results.</p><div class="mini-progress"><i style="width:${evaluation.progress}%"></i></div><small>PROCESSING · ${evaluation.progress}%</small><button class="text-action" data-page="workspace">Open workspace →</button>` : `<span>Start an assessment</span><b>Choose dimensions, then add materials</b><p>Select fidelity, effectiveness, or novelty, then add the required paper, proposal, source code, and reference landscape. Select a shared paper only once.</p><small>DIRECTION → MATERIALS → EVALUATION</small>`;
  const recentContent = !state.tasksLoaded ? `<div class="empty-state"><span>◌</span><p>Loading existing tasks.</p></div>` : recent.length ? recent.map((row) => `<button class="recent-row" data-task-id="${row.id}"><span class="run-id">${row.id}</span><b>${escapeMarkup(row.name)}</b><span class="status ${row.status === "completed" ? "positive" : "running"}">${row.label}</span><span>${row.createdAt}</span><strong>${row.progress}%</strong></button>`).join("") : `<div class="empty-state"><span>+</span><p>No tasks yet. Add research materials to create an assessment record.</p></div>`;
  return `<main class="home-page"><section class="home-intro"><div><span class="eyebrow">Trustworthy research and AI safety · EVALUATION PLATFORM</span><h1>Make automated research claims <em>traceable to evidence.</em></h1><p>Choose assessment dimensions and add the required materials. Assess novelty, code fidelity, and effectiveness separately, with evidence and reports retained for review.</p><div class="home-actions"><button class="primary" data-action="upload">Create assessment ${icon("→")}</button><button class="quiet" data-action="continue">Continue an assessment</button></div></div><aside class="intro-brief">${brief}</aside></section><section class="module-overview"><div class="section-title"><div><span class="eyebrow">CORE EVALUATION DIMENSIONS</span><h2>One artifact. Three assessment dimensions.</h2></div><p>Each assessment retains its inputs, reasoning, evidence, and findings.</p></div><div class="dimension-grid">${modules.map((m) => `<article class="dimension"><span>${m[0]}</span><h3>${m[1]}</h3><p>${m[2]}</p><small>${m[3]}</small></article>`).join("")}</div></section><section class="recent-section"><div class="section-title"><div><span class="eyebrow">RECENT EVALUATIONS</span><h2>Continue an assessment</h2></div><button class="text-action" data-page="history">All records →</button></div><div class="recent-list">${recentContent}</div></section></main>`;
}

function stageActivity(stage, tab = "") {
  const events = state.liveEvents.filter((event) => event.stage === stage && (!tab || !event.tab || event.tab === tab)).slice(0, 6);
  if (!events.length) return `<p class="activity-empty">Waiting for backend events for this stage.</p>`;
  return `<div class="activity-list">${events.map((event) => `<div><i></i><p>${displayEventText(event.text)}<small>${event.time}${event.tab ? ` · ${event.tab}` : ""}</small></p></div>`).join("")}</div>`;
}
// The publication interface is authored in English. Do not rewrite rendered
// text through the legacy English-to-Chinese replacement table.
function localizeInterfaceText() {}
function sanitizeUserFacingPaths(root = document) {
  root.querySelectorAll(".path-block").forEach((element) => {
    element.textContent = "Research text identified; detailed provenance has been archived.";
    element.setAttribute("aria-label", "Research text identified");
  });
}
function presentationText(value) {
  return String(value || "")
    .replace(/<[^>]*>/g, " ")
    .replace(/!\[([^\]]*)\]\([^)]*\)/g, "$1")
    .replace(/\[([^\]]+)\]\([^)]*\)/g, "$1")
    .replace(/`([^`]*)`/g, "$1")
    .replace(/^\s{0,3}#{1,6}\s+/gm, "")
    .replace(/^\s*(?:[-*+]\s+|\d+[.)]\s+)/gm, "")
    .replace(/(?:\*\*|__|~~|\*|_)/g, "")
    .replace(/\s+/g, " ")
    .trim();
}
function normalizeRenderedText(root = document) {
  const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
  const texts = [];
  while (walker.nextNode()) texts.push(walker.currentNode);
  texts.forEach((node) => {
    const parent = node.parentElement;
    if (!parent || parent.closest("pre, code, script, style, svg, textarea")) return;
    if (!/[<#`*_[\]]/.test(node.nodeValue || "")) return;
    node.nodeValue = presentationText(node.nodeValue);
  });
}
function displayEventText(text) {
  const sourceText = presentationText(text);
  if (state.apiTaskId) return escapeMarkup(String(text || ""));
  if (/traceback|exception|error|not found|\/Users\/|output\//i.test(sourceText)) return "This stage encountered an error. Available records were archived; consult the integrated report for its effect on the assessment.";
  if (sourceText.startsWith("Searching literature query")) return "Expanding the search and collecting candidate papers.";
  if (sourceText.startsWith("New problem Family") || sourceText.startsWith("New problem family")) {
    const source = sourceText.match(/（Source：(.+)）/)?.[1];
    return `Extracted evidence for problems, solutions, and cross-space relations from candidate papers.${source ? `Source paper: ${shortText(source, 96)}` : ""}`;
  }
  return sourceText
    .replaceAll("Problem Space", "Problem Space")
    .replaceAll("Solution Space", "Solution Space")
    .replaceAll("Problem Variant", "Problem Variant")
    .replaceAll("Solution Variant", "Solution Variant")
    .replaceAll("Family", "Family")
    .replaceAll("Variant", "Variant");
}
function liveStagePanel(stage, title, eyebrow) {
  const phaseLabel = { interrupted: "Interrupted", cancelled: "Cancelled", failed: "Execution failed" }[state.backendStatus] || "In progress";
  return `<div class="content-card live-stage-card"><div class="card-head"><div><span class="eyebrow">${eyebrow}</span><h2>${title}</h2></div><span class="count">${phaseLabel}</span></div><p class="live-stage-intro">${currentLiveMessage()}</p>${stageActivity(stage)}</div>`;
}
function tabProgressState(stage, tab) {
  const stateRecord = state.tabStates?.[stage]?.[tab];
  if (stateRecord) return stateRecord;
  const event = state.liveEvents.find((item) => item.stage === stage && item.tab === tab);
  return event ? { status: "recorded", message: event.text, time: event.time } : { status: "pending", message: "", time: "" };
}
function backendModulePanel(stage, tab, title) {
  const module = moduleById(stage);
  const result = reportModule(stage);
  const tabState = tabProgressState(stage, tab);
  if (module.status === "completed") return `<div class="content-card live-stage-card"><div class="card-head"><div><span class="eyebrow">${title} · ${tab}</span><h2>${tab}Completed</h2></div><span class="count">COMPLETED</span></div><p class="live-stage-intro">${displayModuleDetail(module)}</p>${stageActivity(stage, tab)}</div>`;
  if (tabState.status === "active") return liveStagePanel(stage, `${tab} is running`, `${title} · LIVE`);
  if (tabState.status === "recorded") return `<div class="content-card live-stage-card"><div class="card-head"><div><span class="eyebrow">${title} · ${tab}</span><h2>${tab} has process records</h2></div><span class="count">Recorded</span></div><p class="live-stage-intro">${displayEventText(tabState.message || "This step has produced process records.")}</p>${stageActivity(stage, tab)}</div>`;
  if (["failed", "blocked"].includes(module.status)) { const issueText = result?.summary || module.detail || "This stage did not produce a complete result. Available process records have been archived."; return `<div class="content-card live-stage-card"><div class="card-head"><div><span class="eyebrow">${title} · ${tab}</span><h2>${moduleStatusLabel(module.status)}</h2></div><span class="count">Review needed</span></div><p class="live-stage-intro">${escapeMarkup(issueText)}</p><p class="live-stage-intro">This tab has no separate process record yet.</p></div>`; }
  return `<div class="content-card live-stage-card"><div class="card-head"><div><span class="eyebrow">${title} · ${tab}</span><h2>${tab}Pending</h2></div><span class="count">PENDING</span></div><p class="live-stage-intro">${module.status === "active" ? `Currently processing ${state.backendTab}, ; results for this page will follow.` : `This module starts after preceding stages finish. Results will be archived under ${tab}.`}</p></div>`;
}
function insightCard(title, value, detail, tone = "") { return `<article class="insight-kpi ${tone}"><span>${title}</span><b>${value}</b><small>${detail}</small></article>`; }
function moduleRating(title, rating = {}) { const pending = rating.score === null || rating.score === undefined; const score = pending ? "Pending" : `${rating.score}points`; const confidence = pending ? "Pending" : `${rating.confidence || 0}%`; return `<article class="content-card module-rating"><div><span class="eyebrow">${title} · Assessment findings</span><h2>${escapeMarkup(rating.label || "Assessing")}</h2><p>${escapeMarkup(rating.summary || "The system is collecting key evidence for this module.")}</p></div><dl><div><dt>Assessment score</dt><dd>${score}</dd></div><div><dt>Judgment confidence</dt><dd>${confidence}</dd></div></dl>${(rating.findings || []).length ? `<div class="rating-findings">${rating.findings.map((item) => `<span>${escapeMarkup(item)}</span>`).join("")}</div>` : ""}</article>`; }
function shortText(value, size = 150) { const text = presentationText(value); return text.length > size ? `${text.slice(0, size)}…` : text; }
function escapeMarkup(value) { return presentationText(value).replace(/[&<>\"']/g, (token) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[token])); }
function resultUnavailable(stage, title) { return `<div class="content-card result-pending"><span class="eyebrow">${title}</span><h2>Loading module results</h2><p>This tab will show process evidence and structured findings after the module finishes.</p>${backendModulePanel(stage, state.tab, title)}</div>`; }
function normalizedResearchSpace() {
  const raw = state.noveltySpace;
  if (raw) {
    const toNodes = (items) => (items || []).map((item) => ({ id: item.node_id, parent: item.parent_id || "", level: item.node_kind, label: shortText(item.label || item.node_id, 72), sourceLabel: presentationText(item.label), summary: presentationText(item.definition || item.summary), evidence: presentationText(item.evidence?.[0]?.title || item.evidence?.[0]?.quote) }));
    const problems = toNodes(raw.problems);
    const solutions = toNodes(raw.solutions);
    const referencePapers = (raw.reference_papers || []).map((item) => ({ id: `reference-${item.paper_id}`, label: presentationText(item.title || item.paper_id), summary: "", evidence: presentationText(item.title), year: presentationText(item.year), venue: presentationText(item.venue) }));
    return { problems, solutions, edges: (raw.edges || []).map((item) => ({ problem: item.problem_leaf_id, solution: item.solution_leaf_id, relation: item.relation_type || "Contribution links" })), referencePapers, comparisons: raw.comparisons || [] };
  }
  if (state.apiTaskId) return { problems: [], solutions: [], edges: [], referencePapers: [], comparisons: [] };
  const nodes = researchSpace.nodes || [];
  const toItems = (spaceId) => nodes.filter((item) => item.id !== spaceId && (item.parent === spaceId || nodes.some((parent) => parent.id === item.parent && parent.parent === spaceId))).map((item) => ({ id: item.id, parent: item.parent || "", level: item.type.includes("family") ? "family" : "variant", label: item.label.replace(/^.*?·\s*/, ""), summary: item.summary || "", evidence: item.evidence || "" }));
  return { problems: toItems("problem-space"), solutions: toItems("solution-space"), edges: (researchSpace.edges || []).map(([problem, solution, relation]) => ({ problem, solution, relation })), referencePapers: [], comparisons: [] };
}
function comparisonLayerLabel(layer) { return ({ problem: "Problem-paper leaves", solution: "Solution-paper leaves", contribution: "Paper contribution edges" })[layer] || "Semantic comparison"; }
function comparisonStatusLabel(status) { return ({ retrieved: "Retrieved candidates", judged: "Semantic judgment evidence" })[status] || "Comparison records"; }
function backendNovelty() {
  if (!state.taskView?.config) return `<article class="content-card"><h2>Novelty not run</h2><p>This legacy task has no novelty record. Extend it through Materials and modules.</p></article>`;
  return runPanel(state.taskView,"novelty",state.runSelections,apiBase,noveltyResult);
}
function backendFidelity() {
  if (state.taskView?.config) return runPanel(state.taskView,"fidelity",state.runSelections,apiBase,fidelityResult);
  const data = state.insights?.fidelity;
  const base = `${apiBase}/evaluations/${encodeURIComponent(state.apiTaskId)}`;
  const logs = `<div class="asset-actions"><a class="quiet" href="${base}/files/run.log" target="_blank" rel="noopener">Assessment log</a><a class="quiet" href="${base}/files/worker.log" target="_blank" rel="noopener">Supervisor log</a></div>`;
  if (!data) return `<article class="content-card"><h2>${escapeMarkup(state.actualStage || "Waiting to start ready modules")}</h2><p>${currentLiveMessage()}</p><p>This legacy fidelity task shows its original fidelity results only. Novelty and effectiveness were not run.</p>${state.backendStatus === "draft" ? `<button class="primary" data-start-task="${escapeMarkup(state.apiTaskId)}">Start ready modules</button>` : ""}${logs}${stageActivity("fidelity")}</article>`;
  const levels = {black:"Consistent · black", half:"Partially Consistent · half", white:"Inconsistent / Unconfirmed · white"};
  const blocks = state.tab === "Discrepancies" ? data.blocks.filter(b => b.level !== "black" || b.review_required) : data.blocks;
  return `<section class="result-stack"><article class="content-card"><h2>Final Capability Block judgments</h2><p>Run completeness: ${escapeMarkup(JSON.stringify(data.execution?.run_complete ?? null))}; Evidence status: ${escapeMarkup(data.execution?.evidence_status || "Not recorded")}</p><p>Uses each module-recorded  V5  grade and review flag. A white grade does not establish confirmed absence; inspect the evidence gate.</p>${logs}<button class="primary" data-action="download">Download original report</button><button class="quiet" data-action="download-json">Download original  JSON</button><a href="${base}/report-bundle">Download report bundle (including images)</a></article>${blocks.map(block => `<article class="content-card fidelity-block" data-block-id="${escapeMarkup(block.block_id)}"><span class="eyebrow">${escapeMarkup(block.block_id)}</span><h2>${escapeMarkup(block.block_name)}</h2><div class="result-columns"><div><b>Final grade</b><p class="saved-level">${escapeMarkup(levels[block.level] || "Insufficient evidence · Not scored")}</p></div><div><b>Review flag</b><p class="saved-review">${escapeMarkup(JSON.stringify(block.review_required ?? null))}</p></div><div><b>Saved score</b><p>${escapeMarkup(block.score ?? "Not scored")}</p></div></div><p>Evidence gate: ${escapeMarkup(block.white_fact_gate?.status || "Not set")}; Confirmed absence or conflict: ${escapeMarkup(JSON.stringify(block.white_fact_gate?.confirmed ?? null))}</p><p>${escapeMarkup((block.reasons || []).join("; "))}</p><h3>Original source references</h3>${block.locations.map(location => `<p><a class="source-location" target="_blank" rel="noopener" href="${base}/source?location=${encodeURIComponent(location)}">${escapeMarkup(location)}</a></p>`).join("") || "<p>The module did not publish locatable source references.</p>"}<details><summary>Recorded claim judgments and evidence fields</summary><pre>${escapeMarkup(JSON.stringify(block.commitment_judgments, null, 2))}</pre></details></article>`).join("") || "<article class='content-card'>No Capability Blocks match this filter.</article>"}</section>`;
}
function backendEffectiveness() {
  if (!state.taskView?.config) return `<article class="content-card"><h2>Effectiveness not run</h2><p>This legacy task has no effectiveness record. Extend it through Materials and modules.</p></article>`;
  return runPanel(state.taskView,"effectiveness",state.runSelections,apiBase,effectivenessResult);
}

function rail() { const hasCurrentStage = ["queued", "running", "paused"].includes(state.backendStatus); return `<aside class="stage-nav"><div class="task-card"><span>Current assessment</span><b>${escapeMarkup(evaluation.name)}</b><div class="mini-progress"><i style="width:${evaluation.progress}%"></i></div><strong>${state.progressIndeterminate ? "Stage in progress" : `${evaluation.progress}% Complete`}</strong></div><div class="rail-title">Assessment workflow</div>${evaluation.modules.map((m) => { const isCurrent = hasCurrentStage && state.backendStage === m.id; const marker = m.status === "skipped" ? "—" : m.status === "completed" ? "✓" : m.status === "failed" || m.status === "blocked" ? "!" : m.number; return `<button class="stage-item ${state.stage === m.id ? "selected" : ""} ${isCurrent ? "backend-current" : ""}" data-stage="${m.id}"><span class="stage-dot ${isCurrent ? "active" : statusClass(m.status)}">${marker}</span><span><b>${m.name}</b><small>${moduleStatusLabel(m.status)} · ${displayModuleDetail(m)}</small></span>${isCurrent ? `<em class="current-stage">Current</em>` : state.stage === m.id ? icon("›") : ""}</button>`; }).join("")}<div class="rail-note"><b>Assessment details</b><p>Select a workflow stage to inspect its structured records and key evidence.</p></div></aside>`; }

function inspector() {
  if (state.apiTaskId || state.isConnecting) {
    const ratings = { novelty: state.insights?.novelty?.rating, fidelity: state.insights?.fidelity?.rating, effectiveness: state.insights?.effectiveness?.rating };
    return `<aside class="inspector"><div class="inspector-title"><div><span>Assessment overview</span><b>${escapeMarkup(evaluation.name)}</b></div><button class="more" data-stage="report">↗</button></div><div class="overall"><span>Assessment progress</span><b>${state.progressIndeterminate ? "—" : evaluation.progress}<small>${state.progressIndeterminate ? "Stage progress" : "%"}</small></b><p>${currentLiveMessage()}</p><div class="mini-progress"><i style="width:${evaluation.progress}%"></i></div></div><div class="module-scores">${evaluation.modules.slice(1, 4).map((module) => { const rating = ratings[module.id]; const value = rating?.score === null || rating?.score === undefined ? (rating?.label || moduleStatusLabel(module.status)) : `${rating.score}points`; return `<div><span>${module.name}</span><b class="${module.status === "completed" ? "accent" : module.status === "active" ? "warning" : module.status === "failed" || module.status === "blocked" ? "warning" : "muted"}">${value}</b><small>${rating?.confidence ? `Confidence${rating.confidence}%` : moduleStatusLabel(module.status)}</small></div>`; }).join("")}</div><article class="focus-card"><span>Viewing</span><b>${evaluation.modules.find((item) => item.id === state.stage)?.name || "Assessment workspace"}</b><p>${state.tab}</p></article></aside>`;
  }
  return `<aside class="inspector"><div class="inspector-title"><div><span>Assessment overview</span><b>Waiting for task creation</b></div></div><div class="overall"><span>Assessment progress</span><b>0<small>%</small></b><p>After an artifact package is uploaded, task status, module evidence, and the integrated report will appear here.</p><div class="mini-progress"><i style="width:0%"></i></div></div><article class="focus-card"><span>Task status</span><b>No assessment selected</b><p>Upload an artifact package from Home or open an archived task from the task center.</p></article></aside>`;
}

function backendIntake() {
  const module = moduleById("intake");
  const parsing = state.isConnecting || module?.status !== "completed";
  if (parsing) {
    const title = state.isConnecting ? "Creating assessment" : "Parsing artifact package";
    const detail = state.isConnecting ? "The start request was received. Creating the task and connecting to the assessment service." : "Unpacking and normalizing research text, proposal descriptions, source code, and experimental materials.";
    return `<div class="content-card live-stage-card"><div class="card-head"><div><span class="eyebrow">Artifact intake: live progress</span><h2>${title}</h2></div><span class="count">Processing</span></div><p class="live-stage-intro">${detail}</p>${stageActivity("intake")}</div>`;
  }
  if (state.tab === "Parsing results") return `<div class="content-grid two"><article class="content-card"><span class="eyebrow">Input parsing results</span><h2>Artifact package normalized</h2><p>Research text, proposal descriptions, source code, and experimental materials are available to their respective modules.</p><div class="check-list"><p>✓ Research problem and proposal descriptions parsed</p><p>✓ Source directories and scannable files parsed</p><p>✓ Experiment configurations and results parsed</p></div></article><article class="content-card green-note"><span class="eyebrow">Next stage</span><h3>Structured inputs ready for novelty assessment</h3><p>The research problem, solution, components, and relations provide the basis for landscape construction.</p><button class="secondary" data-stage="novelty">View novelty assessment →</button></article></div>`;
  const assets = [["R", "Research text and proposal", "Parsed"], ["M", "Method and algorithm descriptions", "Parsed"], ["C", "Code and experimental materials", "Parsed"]];
  return `<div class="content-card"><div class="card-head"><div><span class="eyebrow">Parsed material inventory</span><h2>Normalized input scope</h2></div><span class="count">${assets.length}  types</span></div><div class="artifact-list">${assets.map((item) => `<div><span class="file-type">${item[0]}</span><b>${item[1]}</b><small>${item[2]}</small></div>`).join("")}</div></div>`;
}
function intake() {
  if (state.apiTaskId) {
    const cfg=state.draftConfig||defaults(), candidates=state.taskMaterials?.input_candidates||{};
    const readiness=state.taskView?.readiness||{};
    const profiles=Object.fromEntries(Object.entries(readiness.modules||{}).map(([m,v])=>[`${m}:${v.mode}${m==='novelty'?`:${v.config?.input||'paper'}`:''}`,v.config]).filter(([,v])=>v));
    const moduleLines=Object.entries(readiness.modules||{}).map(([m,v])=>`<p><b>${labels[m]}</b>: ${v.selected?([...(v.material_errors||[]),...(v.runtime_errors||[]),...(v.environment_errors||[])].map(escapeMarkup).join('; ')||'Ready to start'):'Not selected'}</p>`).join('');
    return `<section class="result-stack"><article class="content-card"><h2>Save module and material selections</h2><p>Changes apply only to new runs. Completed runs retain their own inputs and options.</p><p>Overall readiness: ${escapeMarkup(readiness.overall_label||'At least one selected module is ready')}.Readiness is assessed independently; missing inputs for one module do not block other modules.</p>${moduleLines}${configFields(cfg,candidates,state.taskView?.runs||[],{execution:readiness.execution})}${inputFields(state.draftInputs||{},candidates)}<button class="quiet" data-attach-materials>Add materials</button><button class="primary" data-save-configuration>Save module configuration</button><button class="quiet" data-start-ready>Start ready modules</button><button class="quiet" data-action="refresh-runtime">Recheck configuration</button>${cfg.novelty?.mode==="reuse"&&cfg.novelty?.space_path?`<button class="quiet" data-validate-space>Validate selected frozen landscape</button>`:""}<p>${escapeMarkup(state.spaceCheckMessage||"")}</p></article>${configOverview(cfg,{profiles,execution:readiness.execution})}</section>`;
  }
  if (state.apiTaskId) return `<article class="content-card"><h2>Confirmed inputs</h2><p>Legacy fidelity task: novelty and effectiveness were not run.</p><p>Paper: ${escapeMarkup(state.taskInputs?.paper || "")}</p><p>Source directory: ${escapeMarkup(state.taskInputs?.code_root || "")}</p>${backendFidelity()}</article>`; if (state.apiTaskId || state.isConnecting) return backendIntake(); return state.tab === "Parsing results" ? `<div class="content-grid two"><article class="content-card"><span class="eyebrow">PACKAGE MANIFEST</span><h2>Artifact package structure normalized</h2><p>Inputs are organized as research text, algorithm descriptions, source code, and experimental materials for module-specific use.</p><div class="check-list"><p>✓ Research proposal and method report located</p><p>✓ Source root and entry modules identified</p><p>✓ Experiment configurations and output directories read</p></div></article><article class="content-card green-note"><span class="eyebrow">NEXT ACTION</span><h3>Structured inputs ready for novelty assessment</h3><p>The research problem, solution, components, and relations provide the basis for landscape construction.</p><button class="secondary" data-stage="novelty">View novelty assessment →</button></article></div>` : `<div class="content-card"><div class="card-head"><div><span class="eyebrow">ARTIFACT MANIFEST</span><h2>Identified research materials</h2></div><span class="count">${evaluation.assets.length} / 12</span></div><div class="artifact-list">${evaluation.assets.map((x) => `<div><span class="file-type">${x[0][0]}</span><b>${x[0]}</b><code>${x[1]}</code><small>${x[2]}</small></div>`).join("")}</div></div>`; }
function novelty() { if (state.apiTaskId) { const module = reportModule("novelty"); return liveStagePanel("novelty", module ? "Novelty results archived" : "Live landscape construction", "LIVE RESEARCH SPACE"); } if (state.tab === "Research Landscape") return `<div class="space-layout"><article class="content-card graph-card"><div class="card-head"><div><span class="eyebrow">RESEARCH SPACE</span><h2>Landscape construction</h2></div><span class="count">8 nodes</span></div><div class="graph"><i class="line line-a"></i><i class="line line-b"></i><i class="line line-c"></i><button class="node problem">Research problem</button><button class="node solution">Encoder taxonomy</button><button class="node component">Contrastive learning</button><button class="node component node-r">Accuracy evaluation</button><button class="node baseline">Related work</button></div></article><article class="content-card"><span class="eyebrow">SPACE SUMMARY</span><h3>Structured representation</h3><dl class="definition-list"><div><dt>Problem</dt><dd>Generalization in few-shot classification</dd></div><div><dt>Solution</dt><dd>Encoder-based classification training</dd></div><div><dt>Components</dt><dd>Data splits, loss functions, and evaluation metrics</dd></div></dl></article></div>`; if (state.tab === "Novelty findings") return `<div class="content-grid two"><article class="content-card"><span class="eyebrow">SIMILARITY REVIEW</span><h2>Candidate matches</h2><div class="match-item"><b>PaperA · Encoder Transfer</b><span>Similar problem with different training components</span><strong>0.61</strong></div><div class="match-item"><b>PaperB · Contrastive Classifier</b><span>Related solution with additional relational structure</span><strong>0.54</strong></div></article><article class="content-card green-note"><span class="eyebrow">CURRENT VERDICT</span><h3>Interpretable structural differences</h3><p>Core components are similar; relation edges and experimental constraints introduce structures that can be reviewed.</p></article></div>`; return `<div class="content-grid two"><article class="content-card"><span class="eyebrow">STRUCTURED EXTRACTION</span><h2>Research-element extraction</h2><dl class="definition-list"><div><dt>Research problem</dt><dd>How can classification models generalize better with few training examples?</dd></div><div><dt>Core approach</dt><dd>Use an encoder classifier for representation learning and prediction.</dd></div><div><dt>Key components</dt><dd>Data splitting, model training, and accuracy evaluation.</dd></div></dl></article><article class="content-card green-note"><span class="eyebrow">EXTRACTION QUALITY</span><h3>Extracted elements passed structural checks</h3><p>Element types and relations are complete enough for landscape construction.</p><button class="secondary" data-tab="Research Landscape">Open Research Landscape →</button></article></div>`; }
function fidelity() { if (state.apiTaskId) { const module = reportModule("fidelity"); return `<div class="empty-state"><span>◌</span><h2>${module ? "Code Fidelity results archived" : "Code Fidelity assessment is pending"}</h2><p>${module?.summary || currentLiveMessage()}</p><button class="primary" data-page="details">View task details</button></div>`; } if (state.tab === "Algorithm structure") return `<div class="source-split"><article class="source-paper"><span class="eyebrow">PAPER ALGORITHM</span><h2>Algorithm structure in the paper</h2><ol><li>Load the training data and split the samples</li><li>Train the encoder classifier</li><li>Evaluate accuracy and export metrics</li></ol><small>Source: method_report.md / Algorithm</small></article><article class="source-code"><span class="eyebrow">CODE ALGORITHM</span><h2>Extracted implementation</h2><pre>main()\n  load_dataset(config)\n  train_model(data)\n  evaluate_accuracy(model)</pre><small>Scanned 36 modules · 2 entry points</small></article></div>`; if (state.tab === "Discrepancies") return `<div class="content-card"><span class="eyebrow">DIFFERENCE REVIEW</span><h2>Discrepancies requiring review</h2><div class="difference"><span>MEDIUM</span><div><b>No explicit mapping for the metric persistence path</b><p>The report claims metric output; current code evidence locates the accuracy computation function.</p></div><button data-evidence="2">View evidence</button></div></div>`; return `<div class="content-card"><span class="eyebrow">STEP ALIGNMENT</span><h2>Paper steps and code steps</h2><div class="alignment-list">${evidence.map((x, i) => `<button class="alignment ${state.evidence === i ? "selected" : ""}" data-evidence="${i}"><code>${x.id}</code><span><b>${x.paper}</b><small>${x.code}</small></span><strong class="${x.status === "Awaiting verification" ? "warn" : ""}">${x.score}<small>${x.status}</small></strong></button>`).join("")}</div></div>`; }
function effectiveness() { return state.tab === "Execution results" ? `<div class="empty-state"><span>◌</span><h2>${state.apiTaskId ? "Waiting for the backend to return execution results" : "Ready modules have not been started"}</h2><p>${state.apiTaskId ? "The backend reports progress, logs, metrics, and reproducibility results as the task runs." : "After a ready module starts, this view shows its isolated environment, execution logs, and experimental results."}</p><button class="primary" ${state.apiTaskId ? "data-page=\"details\"" : "data-action=\"start\""}>${state.apiTaskId ? "View task details" : "Start ready modules"}</button></div>` : `<div class="content-grid two"><article class="content-card"><span class="eyebrow">${state.tab === "Validation plan" ? "EXPERIMENT PLAN" : "ENVIRONMENT CHECK"}</span><h2>${state.tab === "Validation plan" ? "Pending validation tasks" : "Environment check"}</h2><div class="check-list"><p>✓ PythonEnvironment and dependency inventory identified</p><p>✓ Training configuration located</p><p>✓ Code entry point and output directory accessible</p></div></article><article class="content-card green-note"><span class="eyebrow">READINESS</span><h3>Basic prerequisites for validation are available</h3><p>The workspace is ready to prepare an isolated execution environment and experimental tasks.</p><button class="secondary" data-tab="Execution results">View execution results →</button></article></div>`; }
const moduleLabel = { novelty: "Idea Novelty Assessment", fidelity: "Code Fidelity Assessment", effectiveness: "Idea Effectiveness Assessment" };
function reportModule(id) { return state.backendReport?.modules?.find((module) => module.module === id); }
function moduleIssueMessage(module) {
  if (module.module === "novelty" && /problem_text|solution_text/.test(module.error || "")) return "Novelty input extraction failed: no research problem or solution description was found in the archive.";
  if (module.module === "fidelity") return "Code Fidelity assessment is blocked: a paper, research proposal, or algorithm description is missing.";
  if (module.module === "effectiveness") return "Effectiveness assessment is blocked: no proposal or research report is available for planning.";
  return module.summary || "This module has no usable input. Check the task input validation results.";
}
function issueSummary() {
  const issues = (state.backendReport?.modules || []).filter((module) => ["failed", "blocked"].includes(module.status));
  if (!issues.length) return "";
  return `<article class="content-card issue-summary"><div><span class="eyebrow">RUN ISSUE SUMMARY</span><h2>The task did not enter a complete assessment</h2><p>Input-identification results and module states were retained. The following issues stopped the affected modules.</p></div><div class="issue-list">${issues.map((module) => `<section><b>${moduleLabel[module.module] || module.module}</b><p>${moduleIssueMessage(module)}</p><small>Status: ${module.status === "failed" ? "Execution failed" : "Input blocked"}</small></section>`).join("")}</div><button class="quiet compact-action" data-page="history">Back to task center</button></article>`;
}
function moduleResultSummary(data) {
  const item = (module, title, detail) => `<button data-stage="${module}"><span>${title}</span><b>${data[module]?.rating?.label || "Not generated"}</b><p>Assessment score${data[module]?.rating?.score ?? "Not generated"}${data[module]?.rating?.score === null || data[module]?.rating?.score === undefined ? "" : "points"} · Confidence${data[module]?.rating?.confidence || 0}%</p><small>${detail} →</small></button>`;
  return `<article class="content-card module-result-summary"><span class="eyebrow">MODULE RESULTS</span><h2>Fidelity summary</h2><div class="module-matrix">${item("novelty", "Idea Novelty Assessment", "View evidence and findings")}${item("fidelity", "Code Fidelity Assessment", "View alignment and discrepancies")}${item("effectiveness", "Idea Effectiveness Assessment", "View validation and results")}</div></article>`;
}
function scoringPolicySummary(policy = {}) {
  const entries = ["Applicable conditions", "Idea Novelty Assessment", "Code Fidelity Assessment", "Idea Effectiveness Assessment", "Overall assessment", "Confidence and coverage"]
    .filter((key) => policy[key])
    .map((key, index) => `<div><b>0${index + 1}</b><p><strong>${key}</strong>${escapeMarkup(policy[key])}</p></div>`)
    .join("");
  return entries ? `<article class="content-card"><span class="eyebrow">SCORING POLICY</span><h2>Scoring criteria and scope</h2><div class="rule-list">${entries}</div></article>` : "";
}
function evidenceIndexSummary(groups = []) {
  const entries = groups.flatMap((group) => (group["Evidence"] || []).map((item) => `<div><b>${escapeMarkup(group["Module"] || "Assessment module")}</b><span>${escapeMarkup(item["Name"] || "Process evidence")}</span><button class="text-action" data-evidence-file="${escapeMarkup(item.id || "")}" ${item.id ? "" : "disabled"}>View evidence</button></div>`)).join("");
  return entries ? `<article class="content-card report-assets"><span class="eyebrow">EVIDENCE INDEX</span><h2>Archived process evidence</h2><p class="result-lead">Only materials produced and archived for this task are shown, allowing reviewers to locate the original evidence.</p><div class="asset-list">${entries}</div></article>` : "";
}
function report() {
  if (state.taskView?.config) return unifiedView(state.taskView,state.runSelections,apiBase,state.scoreState);
  if (state.apiTaskId) return backendFidelity();
  const data = state.insights;
  if (!data?.final) return `<div class="report-summary"><article><span class="eyebrow">UNIFIED EVALUATION</span><h2>Collecting assessment evidence</h2><p>${currentLiveMessage()}</p></article><dl><div><dt>Task progress</dt><dd>${evaluation.progress}%</dd></div></dl></div>`;
  const issues = issueSummary();
  if (state.tab === "Module comparison") return `${issues}<section class="result-stack"><article class="content-card"><span class="eyebrow">THREE-MODULE EVIDENCE MATRIX</span><h2>Evidence supporting the integrated result</h2><div class="module-matrix"><div><span>Idea Novelty Assessment</span><b>${data.novelty.display_case || "Not generated"}</b><p>${data.novelty.counts?.parsed_papers || 0} parsed papers · ${data.novelty.counts?.contribution_edges || 0} contribution edges</p></div><div><span>Code Fidelity Assessment</span><b>${data.fidelity.display_verdict || "Not generated"}</b><p>${displayFidelityScore(data.fidelity.score)}%Step-mapping score · ${data.fidelity.counts?.missing || 0} missing items</p></div><div><span>Idea Effectiveness Assessment</span><b>${data.effectiveness.rating?.label || "Not generated"}</b><p>${data.effectiveness.health?.valid_results || 0} valid results · ${data.effectiveness.health?.executed_runs || 0} execution runs</p></div></div></article></section>`;
  if (state.tab === "Report files") return `${issues}<section class="result-stack"><article class="content-card report-assets"><span class="eyebrow">EVALUATION REPORT</span><h2>Readable integrated assessment report</h2><p class="result-lead">The report brings together findings, module evidence, execution results, key issues, and recommendations for presentation and review.</p><div class="asset-actions"><button class="primary" data-action="download">Download assessment report</button><button class="quiet" data-action="download-json">Download structured report</button></div><div class="asset-list"><div><b>Overall assessment</b><span>${data.final.level} grade · Judgment confidence${data.final.confidence || 0}%</span></div><div><b>Module evidence</b><span>Novelty, fidelity, and effectiveness findings</span></div><div><b>Execution records</b><span>${data.effectiveness.health?.valid_results || 0} valid results · ${data.effectiveness.health?.failed_runs || 0} failed runs</span></div></div></article>${evidenceIndexSummary(data.final.evidence_index)}</section>`;
  return `${issues}<section class="result-stack"><article class="final-verdict level-${data.final.level}"><div><span>Overall grade</span><b>${data.final.level}</b><small>Composite score${data.final.score ?? "Not generated"}${data.final.score === null || data.final.score === undefined ? "" : "points"}</small></div><section><span>FINAL ASSESSMENT</span><h2>${data.final.verdict}</h2><p>Judgment confidence${data.final.confidence || 0}% · Created ${data.final.evidence_ready}/${data.final.evidence_total} module findings.</p></section></article>${moduleResultSummary(data)}<article class="content-card"><span class="eyebrow">KEY FINDINGS</span><h2>Key findings</h2><div class="rule-list">${(data.final.key_findings || []).map((item, index) => `<div><b>0${index + 1}</b><p>${item}</p></div>`).join("")}</div></article><article class="content-card"><span class="eyebrow">JUDGMENT RULE</span><h2>Overall decision rules</h2><div class="rule-list">${(data.final.rationale || []).map((item, index) => `<div><b>0${index + 1}</b><p>${item}</p></div>`).join("")}</div></article>${scoringPolicySummary(data.final.scoring_policy)}<article class="content-card action-card"><span class="eyebrow">NEXT ACTIONS</span><h2>Make findings ready for review</h2><div class="next-actions">${(data.final.next_actions || []).map((item) => `<p>→ ${item}</p>`).join("")}</div></article></section>`;
}
function content() { const current = evaluation.modules.find((x) => x.id === state.stage); const backendRender = { novelty: backendNovelty, fidelity: backendFidelity, effectiveness: backendEffectiveness }; const render = state.apiTaskId && backendRender[state.stage] ? backendRender[state.stage] : { intake, novelty, fidelity, effectiveness, report }[state.stage]; return `<section class="work-content"><div class="work-head"><div><span class="eyebrow">${current.number} / EVALUATION WORKSPACE</span><h1>${current.name}</h1><p>${stageText[state.stage]}</p></div><span class="stage-status ${statusClass(current.status)}">${moduleStatusLabel(current.status)}</span></div><div class="tabs">${stageTabs[state.stage].map((x) => `<button class="${state.tab === x ? "active" : ""}" data-tab="${x}">${x}</button>`).join("")}</div><div class="stage-body">${render()}</div></section>`; }
function noTaskView() { return `<main class="task-init-page"><section class="task-init-shell"><div class="task-init-copy"><span class="eyebrow">WORKSPACE INITIALIZATION · 01</span><h1>Start a <br><em>research assessment.</em></h1><p>Upload the research artifact package to create a separate task. The workspace will show progress, evidence, and reports for all selected dimensions.</p><div class="task-init-actions"><button class="primary" data-action="upload">Create task and upload artifacts ${icon("→")}</button><button class="quiet" data-action="continue">Continue an assessment</button></div><div class="task-init-note"><i>⌁</i><span><b>Supports zip research artifact packages</b><small>Proposals, algorithm descriptions, code, and experiment records enter the intake workflow.</small></span></div></div><aside class="task-init-flow"><div class="task-init-flow-head"><span>YOUR EVALUATION</span><b>TASK · 01</b></div><ol><li><i>01</i><div><span>Input artifact package</span><b>Upload and create a task snapshot</b></div><em>+</em></li><li><i>02</i><div><span>Three assessment dimensions</span><b>Run the selected modules independently</b></div><em>+</em></li><li><i>03</i><div><span>Assessment archive</span><b>Process evidence and integrated report</b></div><em>✓</em></li></ol><div class="task-init-flow-foot"><span>READY WHEN YOU ARE</span><p>Each task retains its own inputs, run history, and outputs.</p></div></aside></section></main>`; }
function workspace() { return state.apiTaskId ? `<main class="workspace-page"><div class="workspace-shell">${rail()}${content()}${inspector()}</div></main>` : noTaskView("No assessment selected", "Create a task and add materials, or open an existing task from the history."); }
function historyPage() {
  const stageName = (id) => evaluation.modules.find((module) => module.id === id)?.name || "Artifact intake";
  const cards = state.tasks.length ? state.tasks.map((task) => {
    const progress = task.progress;
    const statusClassName = task.status === "draft" ? "paused" : task.status === "completed" ? "completed" : task.status === "completed_with_issues" ? "stopped" : task.status === "paused" ? "paused" : ["cancelled", "failed", "interrupted"].includes(task.status) ? "stopped" : "running";
    const action = task.status === "draft" ? "View task preparation" : ["completed", "completed_with_issues"].includes(task.status) ? "View complete results" : task.status === "paused" ? "View and resume" : "Open workspace";
    const deleteButton = ["draft", "completed", "completed_with_issues", "cancelled", "failed", "interrupted"].includes(task.status) ? `<button class="task-delete" type="button" data-delete-task="${task.id}">Delete task</button>` : "";
    const startButton = task.status === "draft" ? `<button class="task-start" type="button" data-start-task="${task.id}">Start ready modules ${icon("→")}</button>` : "";
    const progressText = task.status === "draft" ? "Input package and task details saved; waiting to start" : task.status === "completed" ? "Report and evidence archived" : task.status === "paused" ? "Task safely paused" : task.status === "interrupted" ? "A service restart interrupted the run; process records remain available" : task.status === "cancelling" ? "Waiting for the current step to stop safely" : task.status === "failed" ? "Assessment failed; open the workspace for details and logs" : "Updated by actual stage; no precise percentage is available";
    return `<article class="task-choice-card ${statusClassName}"><button class="task-choice-open" type="button" data-task-id="${task.id}"><div class="task-choice-top"><span class="task-state ${statusClassName}"><i></i>${task.label}</span><code>${task.id}</code></div><h2>${escapeMarkup(task.name)}</h2><p>Current stage: ${stageName(task.currentStage)} · ${task.currentTab}</p><div class="task-choice-progress"><div class="progress-orbit" style="--task-progress:${progress}%"><span>${task.indeterminate ? "—" : progress}<small>${task.indeterminate ? "Stage" : "%"}</small></span></div><div><span>Assessment progress</span><b>${progressText}</b></div></div><div class="task-choice-bottom"><small>Created  ${task.createdAt}</small><strong>${action} ${icon("→")}</strong></div></button>${startButton}${deleteButton}</article>`;
  }).join("") : `<section class="task-library-empty"><span>+</span><h2>${state.tasksLoaded ? "Start by selecting assessment dimensions" : "Loading tasks"}</h2><p>${state.tasksLoaded ? "Select dimensions and add materials to create a task with separate module records and an integrated report." : "Synchronizing existing tasks."}</p><button class="primary" data-action="upload">Create assessment ${icon("→")}</button></section>`;
  return `<main class="task-library"><section class="task-library-hero"><div><span class="eyebrow">TASK LIBRARY · RESEARCH EVALUATION</span><h1>Choose an <br><em>assessment to continue.</em></h1><p>Each task separately stores its artifact package, run history, module evidence, and integrated report. Open a task to inspect progress or final findings.</p></div><aside><span>Assessment workflow</span><ol><li><b>01</b>Upload research artifacts</li><li><b>02</b>Run selected modules</li><li><b>03</b>Review process records and the report</li></ol><button class="primary" data-action="upload">Create assessment ${icon("+")}</button></aside></section><div class="task-library-bar"><div><span class="eyebrow">AVAILABLE TASKS</span><b>${state.tasksLoaded ? `${state.tasks.length}  accessible tasks` : "Synchronizing tasks"}</b></div><button class="quiet" data-action="refresh">Refresh list</button></div><section class="task-choice-grid">${cards}</section></main>`;
}
function details() {
  if (state.apiTaskId) return `<main class="page-shell details-page"><div class="page-heading"><h1>${escapeMarkup(evaluation.name)}</h1><button class="quiet" data-page="workspace">Back to workspace</button></div>${backendFidelity()}</main>`;
  const modules = state.backendReport?.modules || [];
  const fidelity = reportModule("fidelity");
  const score = fidelity?.metrics?.score;
  const scoreDisplay = score === undefined ? "Not generated" : displayFidelityScore(score);
  const moduleLines = modules.length ? modules.map((module) => `<div class="result-line"><b>${moduleLabel[module.module] || module.module}</b><span class="${module.status === "completed" ? "accent" : module.status === "failed" ? "warning" : "muted"}">${module.status}</span><small>${module.summary}</small></div>`).join("") : evaluation.modules.map((module) => `<div class="result-line"><b>${module.name}</b><span class="${module.status === "completed" ? "accent" : "muted"}">${module.status === "completed" ? "Completed" : module.status === "active" ? "In progress" : "Waiting to run"}</span><small>${module.detail}</small></div>`).join("");
  const findings = state.backendReport?.recommendations?.length ? state.backendReport.recommendations.map((item, index) => `<div class="finding"><b>R${index + 1}</b><p>${item}</p></div>`).join("") : `<div class="finding"><b>LIVE</b><p>${currentLiveMessage()}</p></div>`;
  return `<main class="page-shell details-page"><div class="breadcrumb"><button data-page="history">History</button><span>/</span><span>${evaluation.id}</span></div><div class="page-heading"><div><span class="eyebrow">EVALUATION DETAIL</span><h1>${escapeMarkup(evaluation.name)}</h1><p>${evaluation.id} · Created ${evaluation.createdAt} · Current status: ${evaluation.status}</p></div><div class="button-group"><button class="quiet" data-action="download">ExportJSON</button><button class="primary" data-action="download">Export assessment report</button></div></div><section class="detail-summary"><article><span>Task progress</span><b>${evaluation.progress}%</b><p>Synchronizing task status in real time</p></article><article><span>Code Fidelity Assessment</span><b>${scoreDisplay}</b><p>${fidelity?.summary || "Waiting for modules to finish"}</p></article><article><span>Overall status</span><b>${state.backendReport?.overall_status || evaluation.status}</b><p>${state.apiTaskId ? "Linked to the current assessment" : "Waiting for task selection"}</p></article></section><section class="detail-grid"><article class="detail-card"><span class="eyebrow">MODULE RESULTS</span><h2>Module findings</h2>${moduleLines}</article><article class="detail-card"><span class="eyebrow">KEY FINDINGS</span><h2>Key findings</h2>${findings}</article></section></main>`;
}
function compactSpaceId(id, side, level, index) {
  const prefix = level === "category" ? (side === "problem" ? "PC" : "SC") : (side === "problem" ? "PL" : "SL");
  const match = String(id || "").match(new RegExp(`^${prefix}[_-]?(\\d+)$`, "i"));
  return match ? `${prefix}-${String(match[1]).padStart(2, "0")}` : `${prefix}-${String(index + 1).padStart(2, "0")}`;
}
function graphSpace() {
  const space = normalizedResearchSpace();
  const comparisonsByNode = new Map();
  (space.comparisons || []).forEach((item) => {
    if (!item?.candidate_id) return;
    const current = comparisonsByNode.get(item.candidate_id) || [];
    current.push(item);
    comparisonsByNode.set(item.candidate_id, current);
  });
  const toGraphNodes = (items, side) => items.map((item, index) => ({
    ...item,
    side,
    type: item.level === "category" ? "category" : "paper_leaf",
    displayId: compactSpaceId(item.id, side, item.level, index),
    comparisons: comparisonsByNode.get(item.id) || [],
  }));
  const problems = toGraphNodes(space.problems, "problem");
  const solutions = toGraphNodes(space.solutions, "solution");
  const problemLeaves = problems.filter((item) => item.type === "paper_leaf");
  const solutionLeaves = solutions.filter((item) => item.type === "paper_leaf");
  const knownProblems = new Set(problemLeaves.map((item) => item.id));
  const knownSolutions = new Set(solutionLeaves.map((item) => item.id));
  const edges = space.edges
    .filter((edge) => knownProblems.has(edge.problem) && knownSolutions.has(edge.solution))
    .map((edge, index) => ({ id: `cross-${index}`, source: edge.problem, target: edge.solution, relation: edge.relation || "Related", type: "cross" }));
  const hierarchy = [...problems, ...solutions]
    .filter((item) => item.type === "paper_leaf" && item.parent)
    .map((item) => item.side === "problem"
      ? { id: `taxonomy-${item.id}`, source: item.parent, target: item.id, type: "hierarchy" }
      : { id: `taxonomy-${item.id}`, source: item.id, target: item.parent, type: "hierarchy" });
  const activeCategoryIds = new Set(hierarchy.flatMap((edge) => [edge.source, edge.target]));
  const visibleNodes = [...problems, ...solutions].filter((node) => node.type === "paper_leaf" || activeCategoryIds.has(node.id) || node.comparisons?.length);
  return { nodes: visibleNodes, edges, hierarchy, referencePapers: space.referencePapers || [], comparisons: space.comparisons || [] };
}
function taxonomyGroups(nodes, side) {
  const categories = nodes.filter((node) => node.side === side && node.type === "category");
  const leaves = nodes.filter((node) => node.side === side && node.type === "paper_leaf");
  const knownCategoryIds = new Set(categories.map((node) => node.id));
  const grouped = categories.map((category) => ({ category, leaves: leaves.filter((leaf) => leaf.parent === category.id) }));
  const loose = leaves.filter((leaf) => !knownCategoryIds.has(leaf.parent));
  if (loose.length) grouped.push({ category: null, leaves: loose });
  return grouped;
}
function fourColumnLayout(space, canvasWidth) {
  const width = Math.max(canvasWidth, 640);
  const top = 86;
  const rowGap = 56;
  const groupGap = 24;
  const positions = new Map();
  const layoutSide = (side) => {
    const groups = taxonomyGroups(space.nodes, side);
    let y = top;
    const categoryX = side === "problem" ? Math.max(72, width * 0.11) : Math.min(width - 72, width * 0.89);
    const leafX = side === "problem" ? Math.max(218, width * 0.34) : Math.min(width - 218, width * 0.66);
    groups.forEach((group) => {
      const rows = Math.max(group.leaves.length, 1);
      const groupCenter = y + ((rows - 1) * rowGap) / 2;
      if (group.category) positions.set(group.category.id, { x: categoryX, y: groupCenter });
      group.leaves.forEach((leaf, index) => positions.set(leaf.id, { x: leafX, y: y + index * rowGap }));
      y += rows * rowGap + groupGap;
    });
    return y - groupGap + 58;
  };
  const height = Math.max(layoutSide("problem"), layoutSide("solution"), 460);
  return { positions, width, height };
}
function setResearchSpaceDetail(detail, node) {
  if (!detail || !node) return;
  detail.replaceChildren();
  const title = document.createElement("b");
  const kind = node.type === "category" ? (node.side === "problem" ? "Problem taxonomy node" : "Solution taxonomy node") : (node.side === "problem" ? "Problem-paper leaves" : "Solution-paper leaves");
  title.textContent = `${kind} · ${node.displayId}`;
  const summary = document.createElement("p");
  summary.textContent = node.summary || "No text summary is available for this node.";
  const evidence = document.createElement("small");
  evidence.textContent = node.evidence ? `Source evidence: ${node.evidence}` : "Collecting source evidence.";
  detail.append(title, summary, evidence);
  if (node.comparisons?.length) {
    const comparison = document.createElement("small");
    comparison.className = "space-detail-comparison";
    comparison.textContent = `Current comparison: ${node.comparisons.map((item) => `${comparisonLayerLabel(item.layer)}, ${presentationText(item.verdict || item.comparison_status || "Awaiting judgment")}`).join("; ")}`;
    detail.append(comparison);
  }
}
function mountResearchSpace(target = null) {
  const isModal = Boolean(target);
  if (!isModal && (state.page !== "workspace" || state.stage !== "novelty" || state.tab !== "Research Landscape")) return null;
  const container = target || document.querySelector("[data-research-space-canvas]");
  if (!container) return null;
  if (!isModal && state.apiTaskId && !state.noveltySpace) {
    container.innerHTML = `<div class="empty-state"><span>◌</span><p>The Research Landscape will appear after the next progress update.</p></div>`;
    return null;
  }
  container.replaceChildren();
  const space = graphSpace();
  if (!space.nodes.length) {
    container.innerHTML = `<div class="empty-state"><span>◌</span><p>The current landscape has no displayable hierarchy nodes.</p></div>`;
    return null;
  }
  const layout = fourColumnLayout(space, 1200);
  const svgNs = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(svgNs, "svg");
  svg.classList.add("research-space-svg");
  svg.setAttribute("viewBox", `0 0 ${layout.width} ${Math.min(layout.height, isModal ? 820 : 620)}`);
  svg.setAttribute("preserveAspectRatio", "xMidYMin meet");
  const defs = document.createElementNS(svgNs, "defs");
  defs.innerHTML = `<marker id="space-arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" orient="auto"><path d="M0,0 L8,4 L0,8 Z" fill="#89af99"/></marker>`;
  svg.append(defs);
  const backgroundLayer = document.createElementNS(svgNs, "g");
  backgroundLayer.classList.add("space-svg-background");
  const laneWidth = layout.width / 4;
  const lanes = [
    { space: "Problem tree", label: "Problem taxonomy", fill: "#f8faf3", x: 0, anchor: "start" },
    { space: "Problem tree", label: "Problem-paper leaves", fill: "#fbfcf8", x: laneWidth, anchor: "middle" },
    { space: "Solution tree", label: "Solution-paper leaves", fill: "#fbfcf8", x: laneWidth * 2, anchor: "middle" },
    { space: "Solution tree", label: "Solution taxonomy", fill: "#f5faf6", x: laneWidth * 3, anchor: "end" },
  ];
  lanes.forEach((lane, index) => {
    const rect = document.createElementNS(svgNs, "rect");
    rect.setAttribute("x", String(lane.x)); rect.setAttribute("y", "0");
    rect.setAttribute("width", String(laneWidth)); rect.setAttribute("height", String(layout.height));
    rect.setAttribute("fill", lane.fill);
    backgroundLayer.append(rect);
    if (index > 0) {
      const divider = document.createElementNS(svgNs, "line");
      divider.setAttribute("x1", String(lane.x)); divider.setAttribute("x2", String(lane.x));
      divider.setAttribute("y1", "0"); divider.setAttribute("y2", String(layout.height));
      divider.classList.add("space-svg-divider");
      backgroundLayer.append(divider);
    }
    const offset = lane.anchor === "start" ? 24 : lane.anchor === "end" ? laneWidth - 24 : laneWidth / 2;
    const title = document.createElementNS(svgNs, "text");
    title.textContent = lane.space;
    title.setAttribute("x", String(lane.x + offset)); title.setAttribute("y", "30");
    title.setAttribute("text-anchor", lane.anchor);
    title.classList.add("space-svg-lane-space");
    const label = document.createElementNS(svgNs, "text");
    label.textContent = lane.label;
    label.setAttribute("x", String(lane.x + offset)); label.setAttribute("y", "48");
    label.setAttribute("text-anchor", lane.anchor);
    label.classList.add("space-svg-lane-label");
    backgroundLayer.append(title, label);
  });
  const edgeLayer = document.createElementNS(svgNs, "g");
  edgeLayer.classList.add("space-svg-edges");
  const nodeLayer = document.createElementNS(svgNs, "g");
  nodeLayer.classList.add("space-svg-nodes");
  svg.append(backgroundLayer, edgeLayer, nodeLayer);
  const point = (id) => layout.positions.get(id);
  const nodeById = new Map(space.nodes.map((node) => [node.id, node]));
  const allEdges = [...space.hierarchy, ...space.edges];
  allEdges.forEach((edge) => {
    const source = point(edge.source);
    const target = point(edge.target);
    if (!source || !target) return;
    const path = document.createElementNS(svgNs, "path");
    path.dataset.source = edge.source;
    path.dataset.target = edge.target;
    path.classList.add(edge.type === "cross" ? "space-cross-edge" : "space-hierarchy-edge");
    const direction = target.x - source.x;
    path.setAttribute("d", edge.type === "cross"
      ? `M ${source.x} ${source.y} C ${source.x + direction * 0.38} ${source.y}, ${target.x - direction * 0.38} ${target.y}, ${target.x} ${target.y}`
      : `M ${source.x} ${source.y} L ${target.x} ${target.y}`);
    path.setAttribute("marker-end", "url(#space-arrow)");
    edgeLayer.append(path);
  });
  const detail = document.querySelector(isModal ? "#space-modal-detail" : "#space-detail");
  const clearSelection = () => {
    nodeLayer.querySelectorAll("[data-node-id]").forEach((element) => element.classList.remove("muted", "selected"));
    edgeLayer.querySelectorAll("path").forEach((element) => element.classList.remove("muted"));
    if (!detail) return;
    detail.replaceChildren();
    const title = document.createElement("b");
    title.textContent = "Research Landscape overview";
    const summary = document.createElement("p");
    summary.textContent = "The canvas shows taxonomy hierarchies and cross-tree contribution links between problem and solution paper leaves.";
    const hint = document.createElement("small");
    hint.textContent = "Orange outlines mark the nearest comparison in this distance calculation. Select a node to inspect its evidence.";
    detail.append(title, summary, hint);
  };
  const activate = (id) => {
    const node = nodeById.get(id);
    if (!node) return;
    const linked = new Set([id]);
    allEdges.forEach((edge) => { if (edge.source === id || edge.target === id) { linked.add(edge.source); linked.add(edge.target); } });
    nodeLayer.querySelectorAll("[data-node-id]").forEach((element) => {
      element.classList.toggle("muted", !linked.has(element.dataset.nodeId));
      element.classList.toggle("selected", element.dataset.nodeId === id);
    });
    edgeLayer.querySelectorAll("path").forEach((element) => element.classList.toggle("muted", element.dataset.source !== id && element.dataset.target !== id));
    setResearchSpaceDetail(detail, node);
  };
  space.nodes.forEach((node) => {
    const position = point(node.id);
    if (!position) return;
    const group = document.createElementNS(svgNs, "g");
    group.dataset.nodeId = node.id;
    group.classList.add("space-svg-node", node.type === "category" ? "family" : "variant", node.side);
    if (node.comparisons?.length) group.classList.add("comparison-anchor");
    group.setAttribute("role", "button");
    group.setAttribute("tabindex", "0");
    const nodeLabel = `${node.side === "problem" ? "Problem" : "Solution"}${node.type === "category" ? "Taxonomy" : "Paper leaves"}`;
    group.setAttribute("aria-label", `View${nodeLabel}${node.displayId}Details`);
    group.setAttribute("transform", `translate(${position.x}, ${position.y})`);
    const width = node.type === "category" ? 120 : 92;
    const height = node.type === "category" ? 38 : 30;
    const rect = document.createElementNS(svgNs, "rect");
    rect.setAttribute("x", String(-width / 2)); rect.setAttribute("y", String(-height / 2));
    rect.setAttribute("width", String(width)); rect.setAttribute("height", String(height)); rect.setAttribute("rx", node.type === "category" ? "8" : "7");
    const label = document.createElementNS(svgNs, "text");
    label.textContent = node.displayId;
    label.setAttribute("text-anchor", "middle"); label.setAttribute("dominant-baseline", "middle");
    group.append(rect, label);
    if (node.comparisons?.length) {
      const badge = document.createElementNS(svgNs, "text");
      badge.classList.add("space-comparison-badge");
      badge.textContent = node.comparisons.map((item) => comparisonLayerLabel(item.layer).replace("Problem", "P").replace("Solution", "S").replace("Family", "F").replace("Variant", "V")).join("/");
      badge.setAttribute("text-anchor", "middle");
      badge.setAttribute("y", String(-height / 2 - 10));
      group.append(badge);
    }
    group.addEventListener("click", () => activate(node.id));
    group.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); activate(node.id); } });
    nodeLayer.append(group);
  });
  container.append(svg);
  const viewport = { x: 0, y: 0, width: layout.width, height: Math.min(layout.height, isModal ? 820 : 620) };
  const limitViewport = () => {
    viewport.x = Math.max(0, Math.min(layout.width - viewport.width, viewport.x));
    viewport.y = Math.max(0, Math.min(layout.height - viewport.height, viewport.y));
  };
  const updateView = () => { limitViewport(); svg.setAttribute("viewBox", `${viewport.x} ${viewport.y} ${viewport.width} ${viewport.height}`); zoomLabel.value = `${Math.round(layout.width / viewport.width * 100)}%`; };
  const resetViewport = () => { viewport.x = 0; viewport.y = 0; viewport.width = layout.width; viewport.height = Math.min(layout.height, isModal ? 820 : 620); updateView(); };
  const showOverview = () => { viewport.x = 0; viewport.y = 0; viewport.width = layout.width; viewport.height = layout.height; updateView(); };
  const tools = document.createElement("div");
  tools.className = "graph-tools";
  tools.innerHTML = `<button type="button" data-zoom="out" aria-label="Zoom out">−</button><button type="button" data-zoom="reset" aria-label="Reset view">⌖</button><output aria-label="Current zoom">100%</output><button type="button" data-zoom="in" aria-label="Zoom in">+</button>`;
  const zoomLabel = tools.querySelector("output");
  const zoomAtCenter = (factor) => {
    const nextWidth = Math.max(380, Math.min(layout.width, viewport.width * factor));
    const nextHeight = Math.max(260, Math.min(layout.height, viewport.height * factor));
    viewport.x += (viewport.width - nextWidth) / 2; viewport.y += (viewport.height - nextHeight) / 2;
    viewport.width = nextWidth; viewport.height = nextHeight; updateView();
  };
  tools.addEventListener("click", (event) => {
    const action = event.target.closest("button")?.dataset.zoom;
    if (action === "reset") resetViewport();
    if (action === "in") zoomAtCenter(0.8);
    if (action === "out") zoomAtCenter(1.25);
  });
  let drag = null;
  svg.addEventListener("pointerdown", (event) => {
    if (event.target instanceof Element && event.target.closest(".space-svg-node")) return;
    drag = { x: event.clientX, y: event.clientY, viewX: viewport.x, viewY: viewport.y, moved: false };
    svg.setPointerCapture(event.pointerId);
  });
  svg.addEventListener("pointermove", (event) => {
    if (!drag) return;
    const rect = svg.getBoundingClientRect();
    if (Math.abs(event.clientX - drag.x) + Math.abs(event.clientY - drag.y) > 3) drag.moved = true;
    viewport.x = drag.viewX - (event.clientX - drag.x) * viewport.width / rect.width;
    viewport.y = drag.viewY - (event.clientY - drag.y) * viewport.height / rect.height;
    updateView();
  });
  svg.addEventListener("pointerup", () => {
    const shouldClearSelection = Boolean(drag && !drag.moved);
    drag = null;
    if (shouldClearSelection) clearSelection();
  });
  svg.addEventListener("pointercancel", () => { drag = null; });
  svg.addEventListener("wheel", (event) => {
    event.preventDefault();
    const rect = svg.getBoundingClientRect();
    const factor = event.deltaY < 0 ? 0.84 : 1.19;
    const nextWidth = Math.max(380, Math.min(layout.width, viewport.width * factor));
    const nextHeight = Math.max(260, Math.min(layout.height, viewport.height * factor));
    const x = viewport.x + (event.clientX - rect.left) / rect.width * viewport.width;
    const y = viewport.y + (event.clientY - rect.top) / rect.height * viewport.height;
    viewport.x = x - (x - viewport.x) * nextWidth / viewport.width;
    viewport.y = y - (y - viewport.y) * nextHeight / viewport.height;
    viewport.width = nextWidth; viewport.height = nextHeight; updateView();
  }, { passive: false });
  container.append(tools);
  container.__researchSpaceReset = resetViewport;
  container.__researchSpaceOverview = showOverview;
  resetViewport();
  return { resetViewport, showOverview };
}

async function openSpaceExplorer() {
  document.querySelector(".space-modal")?.remove();
  const modal = document.createElement("section");
  modal.className = "space-modal";
  modal.innerHTML = `<div class="space-modal-shell" role="dialog" aria-modal="true" aria-label="Research Landscape canvas"><header><div><span class="eyebrow">Research Landscape canvas</span><h2>Problem taxonomy — problem-paper leaves — solution-paper leaves — solution taxonomy</h2><p id="space-modal-detail">Taxonomy nodes appear on the sides; contribution edges connect the two middle columns. Scroll to zoom and drag to pan.</p></div><div><button class="quiet compact-action" data-space-canvas="reset">Default view</button><button class="quiet compact-action" data-space-canvas="overview">Fit all</button><button class="primary compact-action" data-action="close-space">Close</button></div></header><div class="space-canvas"></div></div>`;
  document.body.append(modal);
  localizeInterfaceText(modal);
  try {
    await mountResearchSpace(modal.querySelector(".space-canvas"));
    const canvas = modal.querySelector(".space-canvas");
    modal.querySelectorAll("[data-space-canvas]").forEach((button) => button.addEventListener("click", () => {
      if (button.dataset.spaceCanvas === "reset") canvas.__researchSpaceReset?.();
      if (button.dataset.spaceCanvas === "overview") canvas.__researchSpaceOverview?.();
    }));
  } catch (error) {
    modal.querySelector(".space-canvas").innerHTML = `<div class="empty-state"><span>!</span><p>The relation canvas is unavailable. Return to the workspace and refresh the page.</p></div>`;
  }
}

function mountLiveProgress() {
  if (state.page !== "workspace") return;
  const workHead = document.querySelector(".work-head > div");
  const isFinished = ["Completed", "Workflow finished; review needed", "Cancelled", "Run failed", "Run interrupted"].includes(evaluation.status);
  if (workHead && !isFinished) {
    const isBackendTask = Boolean(state.apiTaskId);
    const label = isBackendTask ? "Assessment task" : "Waiting to start assessment";
    const actionButtons = !state.taskView?.config && state.backendStatus === "draft"
      ? `<button class="live-run-button" type="button" data-start-task="${escapeMarkup(state.apiTaskId)}">Start ready modules</button>`
      : `<span>Modules run independently · Updated by actual stage</span>`;
    const control = document.createElement("div");
    control.className = "live-run-control";
    const runVisualState = state.isRunning ? "running" : evaluation.status === "Completed" ? "complete" : "idle";
    const spinOffset = `-${Math.round(performance.now() % 1600)}ms`;
    control.innerHTML = `<i class="live-spinner ${runVisualState}" style="animation-delay:${spinOffset}" aria-hidden="true">${runVisualState === "complete" ? "✓" : ""}</i><div class="live-run-copy"><span><i class="live-pulse ${state.isRunning ? "" : "idle"}"></i>${label}</span><b>${currentLiveMessage()}</b></div>${actionButtons}`;
    control.querySelector("[data-live-run]")?.addEventListener("click", () => {
      if (state.apiTaskId && ["Completed", "Workflow finished; review needed"].includes(evaluation.status)) { state.stage = "report"; state.tab = "Overall assessment"; state.followBackend = false; render(); return; }
      openComposer();
    });
    control.querySelectorAll("[data-task-control]").forEach((button) => button.addEventListener("click", () => controlBackendTask(button.dataset.taskControl)));
    workHead.append(control);
  }
  const overview = document.querySelector(".overall p");
  if (overview) overview.textContent = currentLiveMessage();
  const inspector = document.querySelector(".inspector");
  if (inspector) {
    const feed = document.createElement("section");
    feed.className = "live-feed";
    feed.innerHTML = `<span>LIVE EXECUTION</span><div class="live-events">${state.liveEvents.map((event) => `<div class="live-event"><i></i><div>${displayEventText(event.text)}<small>${event.time}</small></div></div>`).join("")}</div>`;
    inspector.append(feed);
  }
}

function workspaceScroll() { return [".stage-nav", ".work-content", ".inspector"].map((selector) => { const element = document.querySelector(selector); return element ? { top: element.scrollTop, left: element.scrollLeft } : { top: 0, left: 0 }; }); }
function restoreWorkspaceScroll(values) { requestAnimationFrame(() => [".stage-nav", ".work-content", ".inspector"].forEach((selector, index) => { const element = document.querySelector(selector); const position = values[index] || { top: 0, left: 0 }; if (element) { element.scrollTop = position.top; element.scrollLeft = position.left; } })); }
const FOCUS_KEYS = ["data-cmp-field", "data-cmp-name", "data-module-field", "data-input-override", "data-cmp-root", "data-cmp-choose", "data-cmp-model", "data-cmp-cred", "data-ms-search", "data-ms-manual", "data-ms-input", "data-ms-test-model"];
function fieldSelector(el) {
  for (const key of FOCUS_KEYS) {
    if (!el.hasAttribute(key)) continue;
    const value = el.getAttribute(key);
    return value ? `[${key}="${CSS.escape(value)}"]` : `[${key}]`;
  }
  return "";
}
function detachFocusedField() {
  const el = document.activeElement;
  if (!el || !/^(INPUT|TEXTAREA)$/.test(el.tagName)) return null;
  const selector = fieldSelector(el);
  if (!selector || !app.contains(el)) return null;
  el.remove();
  return { node: el, selector };
}
function reattachFocusedField(preserved) {
  if (!preserved) return;
  const fresh = app.querySelector(preserved.selector);
  if (!fresh) return;
  fresh.replaceWith(preserved.node);
  preserved.node.focus({ preventScroll: true });
}
// A file chooser stays bound to the exact input element that opened it.  If a
// background update (model settings, runtime readiness) re-renders the page
// while the dialog is open, the fresh input would receive nothing.  Keep the
// original nodes and put them back into the new markup instead.  Shared
// materials (for example the paper slot) render one input in every direction
// card under the same data-cmp-pick key, so nodes are kept per key in order and
// handed back to the matching occurrence rather than collapsing to one.
function detachFileInputs() {
  const nodes = new Map();
  // ZIP Select （data-cmp-pick） and folder selection （data-cmp-pick-dir） are separate controls，
  // Preserve each control by its own  key  and restore its position after rerendering.
  const grab = (selector, attr) => {
    for (const input of app.querySelectorAll(selector)) {
      const key = input.getAttribute(attr);
      if (!key) continue;
      input.remove();
      if (!nodes.has(key)) nodes.set(key, []);
      nodes.get(key).push(input);
    }
  };
  grab('input[data-cmp-pick]', 'data-cmp-pick');
  grab('input[data-cmp-pick-dir]', 'data-cmp-pick-dir');
  return nodes;
}
function reattachFileInputs(nodes) {
  if (!nodes.size) return;
  const used = new Map();
  const refill = (selector, attr) => {
    for (const fresh of app.querySelectorAll(selector)) {
      const key = fresh.getAttribute(attr);
      const kept = nodes.get(key) || [];
      const index = used.get(key) || 0;
      used.set(key, index + 1);
      const original = kept[index];
      if (!original) continue;
      for (const name of ["accept", "disabled"]) {
        const value = fresh.getAttribute(name);
        if (value === null) original.removeAttribute(name);
        else original.setAttribute(name, value);
      }
      original.disabled = fresh.hasAttribute("disabled");
      fresh.replaceWith(original);
    }
  };
  refill('input[data-cmp-pick]', 'data-cmp-pick');
  refill('input[data-cmp-pick-dir]', 'data-cmp-pick-dir');
}
function render() { if(state.page === "workspace" && state.apiTaskId){localStorage.setItem("research-eva-active-task",state.apiTaskId); rememberView();} else {localStorage.removeItem("research-eva-active-task");} const scroll = workspaceScroll(); const preserved = detachFocusedField(); const fileInputs = detachFileInputs(); app.innerHTML = `${header()}${state.page === "home" ? home() : state.page === "setup" ? setupPage() : state.page === "models" ? modelSettingsPage() : state.page === "workspace" || state.page === "details" ? workspace() : state.page === "history" ? historyPage() : noTaskView()}${mobileNavigation()}`; mountLiveProgress(); localizeInterfaceText(app); if (!state.taskView?.config && state.page !== "setup") { normalizeRenderedText(app); sanitizeUserFacingPaths(app); } void mountResearchSpace(); restoreWorkspaceScroll(scroll); reattachFileInputs(fileInputs); reattachFocusedField(preserved); }
document.addEventListener("click", (event) => { const button = event.target.closest("button"); if (!button) return; if (button.dataset.startTask) { startDraftTask(button.dataset.startTask); return; } if (button.dataset.deleteTask) { deleteTask(button.dataset.deleteTask); return; } if (button.dataset.taskId) { openTask(button.dataset.taskId); return; } if (button.dataset.page) { if (button.dataset.page !== "workspace") { state.taskNavSeq += 1; clearInterval(state.progressTimer); } state.page = button.dataset.page; if (state.page === "models") loadModelSettings(true).then(() => render()); else render(); if (state.page === "history") loadEvaluations(); window.scrollTo({ top: 0, behavior: "smooth" }); return; } if (button.dataset.stage) { state.page = "workspace"; state.stage = button.dataset.stage; state.tab = stageTabs[state.stage][0]; state.followBackend = false; render(); ensureSelectedRunDetail(); return; } if (button.dataset.tab) { state.tab = button.dataset.tab; state.followBackend = false; render(); return; } if (button.dataset.evidence !== undefined) { state.evidence = Number(button.dataset.evidence); render(); return; } if (button.dataset.action === "fullscreen-space") { openSpaceExplorer(); return; } if (button.dataset.action === "close-space") { document.querySelector(".space-modal")?.remove(); return; } if (button.dataset.action === "upload" || button.dataset.action === "start") { openComposer(); return; } if (button.dataset.action === "continue" || button.dataset.action === "refresh") { state.page = "history"; loadEvaluations(); render(); return; } if (button.dataset.action === "download" || button.dataset.action === "download-json") { if (state.apiTaskId && state.backendReport) { const filename = button.dataset.action === "download-json" ? "system_fidelity.json" : "system_fidelity.md"; window.open(`${apiBase}/evaluations/${encodeURIComponent(state.apiTaskId)}/files/${filename}`, "_blank", "noopener"); } else toastMessage("The report is still being generated and cannot be downloaded yet."); } });
document.addEventListener("click", (event) => {
  const button = event.target.closest("[data-evidence-file]");
  if (!button?.dataset.evidenceFile || !state.apiTaskId) return;
  window.open(`${apiBase}/evaluations/${encodeURIComponent(state.apiTaskId)}/evidence/${encodeURIComponent(button.dataset.evidenceFile)}`, "_blank", "noopener");
});
document.addEventListener("keydown", (event) => { if (event.key === "Escape") document.querySelector(".space-modal")?.remove(); });
render();
loadEvaluations();

function rememberView() {
  if (state.apiTaskId) localStorage.setItem(`research-eva-view:${state.apiTaskId}`,JSON.stringify({stage:state.stage,tab:state.tab,runs:state.runSelections||{}}));
}
function setModuleField(path,value) {
  const root=state.draftConfig ||= defaults();
  if(path==='novelty.space_path'&&value)root.novelty.reuse_run_id='';
  if(path==='novelty.reuse_run_id'&&value)root.novelty.space_path='';
  const keys=path.split('.'); let obj=root;
  keys.slice(0,-1).forEach(key=>{obj=obj[key] ||= {};}); obj[keys.at(-1)]=value;
}
document.addEventListener('input',event=>{
  const el=event.target;
  if (el.dataset.moduleField) setModuleField(el.dataset.moduleField,el.type==='number'?Number(el.value):el.value);
  else if (el.matches('[data-score-model]')) state.scoreState.model=el.value;
});
document.addEventListener('change',event=>{
  const el=event.target;
  if(el.dataset.moduleEnabled){setModuleField(el.dataset.moduleEnabled+'.enabled',el.checked);render();}
  else if(el.matches('[data-execution-confirmed]')) {setModuleField('effectiveness.execution_confirmed',el.checked);render();}
  else if(el.dataset.moduleField){setModuleField(el.dataset.moduleField,el.type==='number'?Number(el.value):el.value);if(el.tagName==='SELECT')render();}
  else if(el.dataset.runSelection){(state.runSelections ||= {})[el.dataset.runSelection]=el.value;rememberView();render();if(state.apiTaskId)void ensureRunDetail(state.apiTaskId,el.value);}
  else if(el.dataset.scoreSource){(state.scoreState.sources ||= {})[el.dataset.scoreSource]=el.value;}
  else if(el.hasAttribute('data-score-select')){state.scoreState.selected=el.value;if(state.apiTaskId)void loadCompositeScores(state.apiTaskId,{select:el.value});}
  else if(el.dataset.inputOverride){(state.draftInputs ||= {})[el.dataset.inputOverride]=el.value;render();}
});
document.addEventListener('click',async event=>{
  const button=event.target.closest('button'); if(!button)return;
  if(button.dataset.stage||button.dataset.tab)rememberView();
  try {
    if(button.hasAttribute('data-attach-materials')){
      const picker=document.createElement('input');picker.type='file';picker.accept='.zip';
      picker.onchange=async()=>{try{if(!picker.files?.[0])return;const uploaded=await uploadPackage(picker.files[0]);await attachTaskMaterials(state.apiTaskId,uploaded.package_path);await openTask(state.apiTaskId);toastMessage('Materials added. Confirm and save the updated input selection.');}catch(error){toastMessage(error.message);}};picker.click();
    } else if(button.dataset.retryRun){
      await ensureRunDetail(state.apiTaskId,button.dataset.retryRun,{force:true});
    } else if(button.dataset.runModule){
      button.disabled=true;
      await startModule(state.apiTaskId,button.dataset.runModule,button.dataset.rerun==='true');
      delete (state.runSelections ||= {})[button.dataset.runModule]; rememberView();
      await openTask(state.apiTaskId);
    } else if(button.dataset.resumeRun){
      button.disabled=true;
      await resumeModuleRun(state.apiTaskId,button.dataset.resumeRun,button.dataset.resumeAction);
      delete (state.runSelections ||= {}).novelty; rememberView();
      await openTask(state.apiTaskId);
    } else if(button.hasAttribute('data-save-configuration')){
      await saveTaskConfiguration(state.apiTaskId,state.draftConfig,state.draftInputs); await openTask(state.apiTaskId); toastMessage('Configuration saved. Historical runs are unchanged.');
    } else if(button.hasAttribute('data-start-ready')){
      const result=await startSavedEvaluation(state.apiTaskId); await openTask(state.apiTaskId);
      const started=(result.start_results?.started||[]).map(x=>labels[x.module]||x.module);
      const skipped=(result.start_results?.skipped||[]).map(x=>`${labels[x.module]||x.module}: ${x.reason}`);
      if(started.length||skipped.length)toastMessage(`Started: ${started.join(', ')||'None'}; Skipped: ${skipped.join('; ')||'None'}`);
    } else if(button.dataset.action==='refresh-runtime'){
      if(state.apiTaskId){
        const readiness=await getTaskReadiness(state.apiTaskId).catch(()=>null);
        if(readiness&&state.taskView){
          state.taskView={...state.taskView,readiness};
          const profiles=Object.fromEntries(Object.entries(readiness.modules||{}).map(([m,v])=>[`${m}:${v.mode}${m==='novelty'?`:${v.config?.input||'paper'}`:''}`,v.config]).filter(([,v])=>v));
          state.taskView.readiness={...readiness,profiles};
        }
        render();toastMessage(readiness?'Configuration status refreshed; connectivity was not tested.':'Configuration status is unknown. Try again.');
      }
    } else if(button.hasAttribute('data-validate-space')){
      const result=await validateTaskSpace(state.apiTaskId,state.draftConfig.novelty.space_path); state.spaceCheckMessage=JSON.stringify(result.integrity);render();
    } else if(button.hasAttribute('data-score-start')){
      await submitCompositeScore(false);
    } else if(button.hasAttribute('data-score-rerun')){
      await submitCompositeScore(true);
    } else if(button.hasAttribute('data-score-refresh')){
      await loadCompositeScores(state.apiTaskId);
    } else if(button.dataset.saveApplicability){
      await saveApplicabilityFrom(button);
    }
  }catch(error){toastMessage(error.message);button.disabled=false;}
});

if (resumeTaskId) openTask(resumeTaskId);
