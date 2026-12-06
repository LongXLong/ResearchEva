const configuredBase = window.RESEARCH_EVA_API_BASE;
// In development, Vite routes /api requests to the local assessment service; only expose port 5174.
// For a separate deployment, set window.RESEARCH_EVA_API_BASE before loading the modules to configure the service URL.
export const apiBase = configuredBase || "/api";

// Credential management is available only through the local admin service (（127.0.0.1  on a separate port); only its URL and admin token are cached here.，
// The token stays in page memory; it is not written to  localStorage/sessionStorage， and contains no API keys.
let adminBase = "";
let adminToken = "";
const ADMIN_TOKEN_HEADER = "X-Research-Eva-Admin-Token";
export function setAdminBase(value) {
  const next = String(value || "").replace(/\/$/, "");
  if (next !== adminBase) adminToken = "";
  adminBase = next;
}
export function adminAvailable() { return Boolean(adminBase); }

async function adminWriteToken(force = false) {
  if (!adminBase) throw new Error("Local administration is unavailable. Open the workspace on the computer running the assessment service to manage credentials.");
  if (adminToken && !force) return adminToken;
  const response = await fetch(`${adminBase}/api/admin/model-settings/token`, { mode: "cors" });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.detail || "Could not obtain an admin token. Open model settings from the local workspace.");
  adminToken = payload.token || "";
  return adminToken;
}

async function requestAbsolute(path, options = {}) {
  if (!adminBase) throw new Error("Local administration is unavailable. Open the workspace on the computer running the assessment service to manage credentials.");
  const method = String(options.method || "GET").toUpperCase();
  const write = method !== "GET";
  const send = (token) => {
    const headers = options.body instanceof FormData ? {} : { "Content-Type": "application/json" };
    return fetch(`${adminBase}${path}`, {
      ...options,
      mode: "cors",
      headers: { ...headers, ...(token ? { [ADMIN_TOKEN_HEADER]: token } : {}), ...(options.headers || {}) },
    });
  };
  let response = await send(write ? await adminWriteToken() : "");
  if (write && response.status === 403) {
    // The process may have restarted with a new token; retry once with a fresh one.
    adminToken = "";
    response = await send(await adminWriteToken(true));
  }
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    // Application-level  404” responses from admin endpoints include a  detail（ValueError → 400/403）；
    // A response without  detail  field in a  404， usually means the backend is older than the frontend and does not expose this route.
    if (response.status === 404 && (!payload.detail || payload.detail === "Not Found")) {
      throw new Error("This admin endpoint is unavailable. Restart the assessment service and refresh the page to load the current version.");
    }
    throw new Error(payload.detail || "Local admin request failed.");
  }
  return payload;
}

async function request(path, options = {}) {
  const headers = options.body instanceof FormData ? {} : { "Content-Type": "application/json" };
  const response = await fetch(`${apiBase}${path}`, {
    headers: { ...headers, ...(options.headers || {}) },
    ...options,
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.detail || "Service request failed. Check the local assessment service.");
  return payload;
}

export async function startEvaluation(packagePath, options = {}, name = "", inputOverrides = {}) {
  const task = await createEvaluation(packagePath, options, name, inputOverrides);
  return startSavedEvaluation(task.id);
}

export function createEvaluation(packagePath, options = {}, name = "", inputOverrides = {}) {
  return request("/evaluations", { method: "POST", body: JSON.stringify({ package_path: packagePath, name, options, input_overrides: inputOverrides }) });
}

export function startSavedEvaluation(taskId) {
  return request(`/evaluations/${encodeURIComponent(taskId)}/start`, { method: "POST", body: "{}" });
}

export function uploadPackage(file) {
  const form = new FormData();
  form.append("archive", file);
  return request("/packages/upload", { method: "POST", body: form });
}

export function inspectPackage(packagePath) {
  return request("/packages/inspect", { method: "POST", body: JSON.stringify({ package_path: packagePath }) });
}

export function getRuntimeReadiness() {
  return request("/runtime/readiness");
}

export function getTaskReadiness(taskId) {
  return request(`/evaluations/${encodeURIComponent(taskId)}/readiness`);
}

export function getEvaluationProgress(taskId) {
  return request(`/evaluations/${encodeURIComponent(taskId)}/progress`);
}

export function getEvaluation(taskId) {
  return request(`/evaluations/${encodeURIComponent(taskId)}`);
}

export function getRunDetail(taskId, runId) {
  return request(`/evaluations/${encodeURIComponent(taskId)}/runs/${encodeURIComponent(runId)}`);
}

export function listEvaluations() {
  return request("/evaluations");
}

export function controlEvaluation(taskId, action) {
  return request(`/evaluations/${encodeURIComponent(taskId)}/${action}`, { method: "POST", body: "{}" });
}

export function deleteEvaluation(taskId) {
  return request(`/evaluations/${encodeURIComponent(taskId)}`, { method: "DELETE" });
}

export const getTaskMaterials = id => request(`/evaluations/${encodeURIComponent(id)}/materials`);
export const saveTaskConfiguration = (id,modules,inputs) => request(`/evaluations/${encodeURIComponent(id)}/configuration`,{method:'PATCH',body:JSON.stringify({modules,inputs})});
export const startModule = (id,module,rerun=false) => request(`/evaluations/${encodeURIComponent(id)}/modules/${module}/start`,{method:'POST',body:JSON.stringify({rerun})});
export const resumeModuleRun = (id,runId,action) => request(`/evaluations/${encodeURIComponent(id)}/runs/${encodeURIComponent(runId)}/resume`,{method:'POST',body:JSON.stringify({action})});
export const validateTaskSpace = (id,space_path) => request(`/evaluations/${encodeURIComponent(id)}/spaces/validate`,{method:'POST',body:JSON.stringify({space_path})});

export const attachTaskMaterials = (id,package_path) => request(`/evaluations/${encodeURIComponent(id)}/materials`,{method:"POST",body:JSON.stringify({package_path})});

// Composite scoring reads completed module runs. Novelty scoring runs asynchronously; routine polling does not trigger it.
export const listCompositeScores = id => request(`/evaluations/${encodeURIComponent(id)}/scores`);
export const getCompositeScore = (id,scoreId) => request(`/evaluations/${encodeURIComponent(id)}/scores/${encodeURIComponent(scoreId)}`);
export const startCompositeScore = (id,body) => request(`/evaluations/${encodeURIComponent(id)}/scores`,{method:"POST",body:JSON.stringify(body)});
export const listApplicability = (id,runId="") => request(`/evaluations/${encodeURIComponent(id)}/scores/applicability?source_run_id=${encodeURIComponent(runId)}`);
export const addApplicability = (id,body) => request(`/evaluations/${encodeURIComponent(id)}/scores/applicability`,{method:"POST",body:JSON.stringify(body)});

// Model settings are read through the main service (names, masked URLs, and key-presence flags only).），Writes use the local admin service only.
export async function getModelSettings() {
  const payload = await request("/model-settings");
  setAdminBase(payload.admin_base || "");
  return payload;
}
export const createModelCredential = (body) => requestAbsolute("/api/admin/model-settings/credentials", { method: "POST", body: JSON.stringify(body) });
export const updateModelCredential = (id, body) => requestAbsolute(`/api/admin/model-settings/credentials/${encodeURIComponent(id)}`, { method: "PATCH", body: JSON.stringify(body) });
export const testModelCredential = (id, model) => requestAbsolute(`/api/admin/model-settings/credentials/${encodeURIComponent(id)}/test`, { method: "POST", body: JSON.stringify({ model }) });
export const saveModelDefaults = (defaults) => requestAbsolute("/api/admin/model-settings/defaults", { method: "PUT", body: JSON.stringify(defaults) });
// Literature settings and connectivity checks use the local admin service; reads are included in  GET /model-settings  responses.
export const saveLiteratureSettings = (body) => requestAbsolute("/api/admin/literature-settings", { method: "PUT", body: JSON.stringify(body) });
export const checkLiteratureSettings = () => requestAbsolute("/api/admin/literature-settings/check", { method: "POST", body: "{}" });
// The backend fetches the model catalog using the saved URL and  Key  to retrieve  /models；Manual model  ID  registrations are stored separately.
export const refreshCredentialModels = (id) => requestAbsolute(`/api/admin/model-settings/credentials/${encodeURIComponent(id)}/models/refresh`, { method: "POST", body: "{}" });
export const addCredentialModel = (id, model) => requestAbsolute(`/api/admin/model-settings/credentials/${encodeURIComponent(id)}/models`, { method: "POST", body: JSON.stringify({ model }) });
