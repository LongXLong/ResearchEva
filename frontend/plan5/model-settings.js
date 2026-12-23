import { addCredentialModel, checkLiteratureSettings, createModelCredential, getModelSettings, refreshCredentialModels, saveLiteratureSettings, saveModelDefaults, testModelCredential, updateModelCredential } from "./api.js";

const esc = (value) => String(value ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");

export const modelState = {
  data: null,
  loading: false,
  error: "",
  editing: "",
  draft: null,
  busy: "",
  tests: {},
  notice: "",
  search: "",
  manualFor: "",
  manualModel: "",
  refreshing: {},
  adding: {},
  // Per-connection refresh sequence: ignore stale responses after a connection changes during a refresh.
  refreshSeq: {},
  // The draft is editable. litSeq prevents stale checks from overwriting more recent results.
  litDraft: null,
  litSeq: 0,
  litChecking: false,
};

const SCOPES = [
  ["fidelity", "Code Fidelity", "Connection and model for fidelity runs."],
  ["effectiveness", "Idea Effectiveness", "Model for planning experiments and assessing coverage."],
  ["novelty.reasoning", "Idea Novelty · Reasoning model", "Taxonomy design, auditing, semantic matching, and relation verification."],
  ["novelty.construction", "Idea Novelty · Construction model", "Retrieval, extraction, and classification when building a Research Landscape."],
];

const INTERFACE_FORMAT = "OpenAI compatible · Chat Completions";

function defaultsOf(data, scope) {
  return data?.defaults?.[scope] || { credential_id: "", model: "" };
}

export function credentialName(data, id) {
  const item = (data?.credentials || []).find((credential) => credential.id === id);
  return item ? item.name : "";
}

// Deduplicate model IDs, prioritizing tested and previously used choices.
// Keep spelling, case, and provider prefixes intact.
export function connectionModels(item) {
  const seen = new Set();
  const result = [];
  const push = (model, source) => {
    const text = String(model || "").trim();
    if (!text || seen.has(text)) return;
    seen.add(text);
    result.push({ model: text, source });
  };
  const catalog = item?.catalog || {};
  const known = new Map((catalog.models || []).map((entry) => [entry.model, entry.source]));
  if (item?.verified?.model) push(item.verified.model, known.get(item.verified.model) || "Preferred");
  for (const model of item?.models || []) push(model, known.get(model) || "Preferred");
  for (const entry of catalog.models || []) push(entry.model, entry.source === "manual" ? "Manually added" : "Discovered");
  return result;
}

function catalogStatusOf(item) {
  const catalog = item?.catalog || {};
  if (!catalog.fetched_at) return { key: "none", label: "Model list not fetched" };
  if (catalog.status === "fresh") return { key: "fresh", label: "Catalog up to date" };
  if (catalog.status === "stale") return { key: "stale", label: "Refresh needed" };
  if (catalog.status === "failed") return { key: "failed", label: "Last refresh failed" };
  return { key: "stale", label: "Refresh needed" };
}

function formatStamp(value) {
  return String(value || "").replace("T", " ").slice(0, 19) || "";
}

// Detect complete endpoints to avoid appending the same path twice.
function urlHint(value) {
  const raw = String(value || "").trim();
  if (!raw) return "Include any API version prefix, such as /v1. Trailing slashes are removed automatically.";
  if (/\/chat\/completions\/?$/i.test(raw)) {
    return `Use the base URL without the chat endpoint. Enter ${raw.replace(/\/chat\/completions\/?$/i, "")}`;
  }
  if (/\/models\/?$/i.test(raw)) {
    return `Use the base URL without the catalog endpoint. Enter ${raw.replace(/\/models\/?$/i, "")}`;
  }
  if (/\/v1\/?$/i.test(raw)) return "";
  return "Keep provider prefixes such as /v1. Model discovery appends /models automatically.";
}

export async function loadModelSettings(force = false) {
  if (modelState.loading) return modelState.data;
  if (modelState.data && !force) return modelState.data;
  modelState.loading = true;
  modelState.error = "";
  try {
    modelState.data = await getModelSettings();
    return modelState.data;
  } catch (error) {
    modelState.error = error.message;
    return null;
  } finally {
    modelState.loading = false;
  }
}

export function applyModelDefaults(composer, data) {
  if (!composer || !data) return;
  const values = data.defaults || {};
  for (const id of ["fidelity", "effectiveness"]) {
    const saved = values[id];
    const current = composer.directions[id].llm;
    // A saved default may point at a service-default address and only carry a
    // hand-typed model name; that is still a complete default and must come back.
    if ((saved?.credential_id || saved?.model) && !current.credential_id && !current.model) {
      composer.directions[id].llm = { credential_id: saved.credential_id || "", model: saved.model || "", needs_confirm: false, save_default: true, tested: "" };
    }
  }
  const novelty = composer.directions.novelty;
  for (const role of ["reasoning", "construction"]) {
    const saved = values[`novelty.${role}`];
    const current = novelty[role];
    if ((saved?.credential_id || saved?.model) && !current.credential_id && !current.model) {
      novelty[role] = { credential_id: saved.credential_id || "", model: saved.model || "", needs_confirm: false, tested: "" };
    }
  }
}

function draftFor(credential) {
  return {
    id: credential?.id || "",
    name: credential?.name || "",
    base_url: credential?.base_url || "",
    api_key: "",
    active: credential ? Boolean(credential.active) : true,
    key_set: Boolean(credential?.key_set),
  };
}

function catalogBlock(item, canManage) {
  const cid = item.id;
  const status = catalogStatusOf(item);
  const catalog = item.catalog || {};
  const all = connectionModels(item);
  const keyword = modelState.search.trim().toLowerCase();
  const shown = keyword ? all.filter((entry) => entry.model.toLowerCase().includes(keyword)) : all;
  const refreshing = Boolean(modelState.refreshing[cid]);
  const manualOpen = modelState.manualFor === cid;
  const test = modelState.tests[cid] || {};
  const discoveredCount = all.filter((entry) => entry.source === "Discovered").length;
  const fetched = formatStamp(catalog.fetched_at);
  return `<div class="ms-catalog" data-catalog="${esc(cid)}" data-catalog-status="${status.key}">
    <div class="ms-catalog-head">
      <b>Model catalog</b>
      <span class="ms-chip is-${status.key}">${esc(status.label)}</span>
      <span class="ms-catalog-count">${all.length ? `${all.length} available · ${discoveredCount} discovered` : "No available models"}</span>
      ${fetched ? `<span class="ms-catalog-time">Last refresh ${esc(fetched)}</span>` : ""}
    </div>
    ${catalog.status === "failed" && catalog.error ? `<p class="ms-catalog-error">${esc(catalog.error)} The last successful catalog was retained. Try again.</p>` : ""}
    ${status.key === "stale" && status.label === "Refresh needed" && catalog.fetched_at ? '<p class="ms-catalog-warn">The connection URL or key changed. Fetch the model list again.</p>' : ""}
    ${all.length ? `<input type="search" class="ms-search" data-ms-search placeholder="Search model IDs" value="${esc(modelState.search)}"/>` : ""}
    ${shown.length ? `<ul class="ms-catalog-list">${shown.map((entry) => `<li><code>${esc(entry.model)}</code><span class="ms-chip is-source">${esc(entry.source)}</span></li>`).join("")}</ul>`
      : all.length ? '<p class="ms-catalog-empty">No matching model ID.</p>'
      : '<p class="ms-catalog-empty">Fetch the model list or add a model ID manually.</p>'}
    ${canManage ? `<div class="ms-catalog-actions">
      <button class="cmp-link" data-ms-action="refresh-models" ${refreshing ? "disabled" : ""}>${refreshing ? "Fetching…" : "Fetch model list"}</button>
      <button class="cmp-link" data-ms-action="manual-toggle">${manualOpen ? "Hide manual entry" : "Add model manually"}</button>
      <input type="text" class="ms-test-input" data-ms-test-model="${esc(cid)}" placeholder="Model ID to test" value="${esc(test.model || "")}"/>
      <button class="cmp-link" data-ms-action="test" ${item.active ? "" : "disabled"}>Test selected model</button>
    </div>` : '<p class="ms-catalog-empty">Fetching, adding, or testing models requires local administration.</p>'}
    ${manualOpen ? `<div class="ms-manual">
      <input type="text" maxlength="200" data-ms-manual placeholder="Enter the model ID, e.g., vendor/model" value="${esc(modelState.manualModel)}"/>
      <button class="cmp-link" data-ms-action="manual-add" ${modelState.adding[cid] ? "disabled" : ""}>${modelState.adding[cid] ? "Adding…" : "Confirm addition"}</button>
      <small>Manually added model IDs remain available after refreshes.</small>
    </div>` : ""}
    ${test.detail ? `<p class="ms-test ${test.ok ? "is-ok" : "is-error"}">${esc(test.detail)}</p>` : ""}
  </div>`;
}

function credentialRow(item) {
  const editing = modelState.editing === item.id;
  const test = modelState.tests[item.id] || {};
  const draft = editing ? modelState.draft : null;
  const canManage = Boolean(modelState.data?.management_enabled);
  const hint = editing ? urlHint(draft.base_url) : "";
  // “Configured” = fields complete; “Test passed” only exists for the address + key
  // generation + model this page (or a previous page load) actually verified.
  const verified = item.verified;
  return `<article class="ms-cred${item.active ? "" : " is-off"}" data-credential="${esc(item.id)}" data-key-generation="${esc(item.key_generation ?? 0)}">
    <div class="ms-cred-head">
      <b>${esc(item.name)}</b>
      <span class="ms-chip ${item.active ? "is-on" : "is-off"}">${item.active ? "Enabled" : "Disabled"}</span>
      <span class="ms-chip ${item.key_set ? "is-key" : "is-warn"}">${item.key_set ? "Key configured" : "Key missing"}</span>
      ${verified ? `<span class="ms-chip is-ok">Test passed · ${esc(verified.model)}</span>` : test.ok === false ? '<span class="ms-chip is-error">Test failed</span>' : ""}
      <code>${esc(item.base_url)}</code>
    </div>
    ${editing ? `<div class="ms-form">
      <label class="cmp-field"><span>Connection name</span><input type="text" maxlength="60" data-ms-input="name" value="${esc(draft.name)}" placeholder="For example: Lab gateway · Shared quota"/></label>
      <div class="cmp-field is-static"><span>API format</span><p class="ms-format">${INTERFACE_FORMAT}</p></div>
      <label class="cmp-field"><span>API base URL</span><input type="text" maxlength="500" data-ms-input="base_url" value="${esc(draft.base_url)}" placeholder="https://gateway.example.org/v1"/></label>
      ${hint ? `<p class="ms-hint">${esc(hint)}</p>` : ""}
      <label class="cmp-field"><span>API key</span><input type="password" autocomplete="off" data-ms-input="api_key" placeholder="${draft.key_set ? "Leave blank to keep the saved key" : "Enter API key"}" value=""/></label>
      <div class="ms-form-actions">
        <button class="cmp-button" data-ms-action="save-edit" ${modelState.busy ? "disabled" : ""}>${modelState.busy === "save" ? "Saving…" : "Save changes"}</button>
        <button class="cmp-button is-quiet" data-ms-action="cancel-edit">Cancel</button>
        <label class="ms-toggle"><input type="checkbox" data-ms-input="active" ${draft.active ? "checked" : ""}/><span>Enable this connection</span></label>
      </div>
      <p class="ms-hint">Leave the key blank to keep the saved value. Disabling a connection prevents new runs. Existing records remain available.</p>
    </div>` : catalogBlock(item, canManage)}
    ${!editing && canManage ? `<div class="ms-cred-actions">
      <button class="cmp-link" data-ms-action="edit">Edit</button>
      <button class="cmp-link" data-ms-action="toggle" data-active="${item.active ? "0" : "1"}">${item.active ? "Disable" : "Enable"}</button>
    </div>` : !editing ? '<p class="ms-hint">Editing and testing require local administration.</p>' : ""}
  </article>`;
}

function newForm() {
  const draft = modelState.draft;
  if (modelState.editing !== "__new") return "";
  const hint = urlHint(draft.base_url);
  return `<div class="ms-form is-new">
    <label class="cmp-field"><span>Connection name</span><input type="text" maxlength="60" data-ms-input="name" value="${esc(draft.name)}" placeholder="For example: Lab gateway · Shared quota"/></label>
    <div class="cmp-field is-static"><span>API format</span><p class="ms-format">${INTERFACE_FORMAT}</p></div>
    <label class="cmp-field"><span>API base URL</span><input type="text" maxlength="500" data-ms-input="base_url" value="${esc(draft.base_url)}" placeholder="https://gateway.example.org/v1"/></label>
    ${hint ? `<p class="ms-hint">${esc(hint)}</p>` : ""}
    <label class="cmp-field"><span>API key</span><input type="password" autocomplete="off" data-ms-input="api_key" value="" placeholder="Keys are submitted to the backend and never returned to the browser"/></label>
    <div class="ms-form-actions">
      <button class="cmp-button" data-ms-action="save-new" ${modelState.busy ? "disabled" : ""}>${modelState.busy === "save" ? "Saving…" : "Save connection"}</button>
      <button class="cmp-button is-quiet" data-ms-action="cancel-edit">Cancel</button>
    </div>
    <p class="ms-hint">After saving, fetch the model list or enter a model ID manually. You can then test the selected model.</p>
  </div>`;
}

function defaultsCard() {
  const data = modelState.data;
  const rows = SCOPES.map(([scope, label, hint]) => {
    const value = defaultsOf(data, scope);
    const name = value.credential_id ? (credentialName(data, value.credential_id) || "Connection no longer exists") : "Use service defaults (environment variables)";
    return `<li><b>${esc(label)}</b><span>${esc(name)}${value.model ? ` · <code>${esc(value.model)}</code>` : ""}</span><small>${esc(hint)}</small></li>`;
  }).join("");
  return `<article class="cmp-card ms-defaults">
    <div class="cmp-card-head"><h2>Dimension defaults</h2><span class="cmp-phase">Applied when creating tasks</span></div>
    <ul class="ms-defaults-list">${rows}</ul>
    <p class="cmp-card-note">Defaults apply to new tasks only. You can change them when you create an assessment.</p>
  </article>`;
}

const LIT_SOURCES = [
  ["openalex", "OpenAlex", "Search scholarly publications. Anonymous requests may be rate limited."],
  ["semantic_scholar", "Semantic Scholar", "Retrieve papers and abstracts. An API key can help avoid rate limits."],
  ["arxiv", "arXiv", "Search the supported computer science categories. No API key is required."],
  ["ieee", "IEEE", "Requires an IEEE API key. Disabled by default."],
];
const LIT_KEYS = [
  ["openalex", "OpenAlex API key", "Optional; increases retrieval and metadata-query limits.", "OPENALEX_API_KEY"],
  ["semantic_scholar", "Semantic Scholar API key", "Optional; used for retrieval, abstract enrichment, and open full-text discovery.", "S2_API_KEY"],
  ["ieee", "IEEE API key", "Required only when IEEE is selected as a retrieval source.", "IEEE_API_KEY"],
];
const LIT_STATUS_STYLE = {
  available: ["is-ok", "Accessible"],
  authentication_failed: ["is-error", "Authentication failed"],
  rate_limited: ["is-warn", "Rate limited"],
  timeout: ["is-error", "Timeout"],
  network_error: ["is-error", "Network failure"],
  invalid_response: ["is-error", "Invalid response"],
  http_error: ["is-error", "API error"],
  missing_key: ["is-warn", "Missing key"],
};
const LIT_KEY_PLACEHOLDER = {
  saved: "Leave blank to keep the stored key",
  cleared: "Cleared; enter a value to enable it again",
  environment: "From backend environment settings; saving here takes precedence",
  anonymous: "Not configured (anonymous access may be rate limited)",
};

function litDraftFor(data) {
  const lit = data?.literature || {};
  return {
    databases: [...(lit.databases || [])],
    start_year: String(lit.start_year ?? ""),
    end_year: String(lit.end_year ?? ""),
    unpaywall_email: lit.unpaywall_email || "",
    clear_email: false,
    keys: { openalex: "", semantic_scholar: "", ieee: "" },
    clear_keys: { openalex: false, semantic_scholar: false, ieee: false },
  };
}

function litPayload(draft) {
  const keys = {};
  const clear_keys = [];
  for (const [source] of LIT_KEYS) {
    if (draft.clear_keys[source]) { clear_keys.push(source); continue; }
    const value = String(draft.keys[source] || "").trim();
    if (value) keys[source] = value;
  }
  const payload = {
    databases: draft.databases,
    start_year: Number(draft.start_year),
    end_year: Number(draft.end_year),
    keys,
    clear_keys,
  };
  if (draft.clear_email) payload.clear_unpaywall_email = true;
  else payload.unpaywall_email = String(draft.unpaywall_email || "").trim();
  return payload;
}

// A valid configuration, a successful probe and a completed landscape are distinct states.
function litNetworkChip(lit) {
  const check = lit?.check;
  if (lit?.errors?.length) return '<span class="ms-chip is-warn">Configuration incomplete</span>';
  if (!check) return '<span class="ms-chip is-key">Configuration complete · Connectivity not checked</span>';
  if (check.config_changed) return '<span class="ms-chip is-warn">Check expired</span>';
  const ok = check.results.filter((item) => item.status === "available").length;
  if (ok === check.results.length) return `<span class="ms-chip is-ok">Check passed · ${esc(formatStamp(check.checked_at))}</span>`;
  if (ok) return '<span class="ms-chip is-warn">Check partially passed · Coverage may be limited</span>';
  return '<span class="ms-chip is-error">Check failed</span>';
}

function litKeyRow(source, label, hint, env, lit, draft) {
  const state = lit.credentials?.[source] || { key_set: false, source: "anonymous", source_label: "Not configured" };
  const cleared = draft.clear_keys[source];
  const originNote = state.source === "environment" ? `(Backend environment settings ${env})` : state.source === "cleared" ? "(Cleared in the interface)" : "";
  return `<div class="ms-lit-key">
    <div class="ms-lit-key-head"><b>${esc(label)}</b>
      <span class="ms-chip ${state.key_set ? "is-key" : "is-warn"}">${state.key_set ? "Configured" : "Not configured"}</span>
      ${originNote ? `<small>${esc(originNote)}</small>` : `<small>${esc(state.source_label)}</small>`}
    </div>
    <input type="password" autocomplete="off" data-lit-key="${esc(source)}" ${cleared ? "disabled" : ""} value="" placeholder="${esc(LIT_KEY_PLACEHOLDER[state.source] || LIT_KEY_PLACEHOLDER.anonymous)}"/>
    <label class="ms-toggle"><input type="checkbox" data-lit-clear-key="${esc(source)}" ${cleared ? "checked" : ""}/><span>Clear stored key and disable fallback to the environment</span></label>
    <small class="ms-hint">${esc(hint)}</small>
  </div>`;
}

function literatureCard() {
  const data = modelState.data;
  const lit = data?.literature || {};
  const draft = modelState.litDraft || (modelState.litDraft = litDraftFor(data));
  const canManage = Boolean(data?.management_enabled);
  const check = lit.check;
  const sourceRows = LIT_SOURCES.map(([source, label, hint]) => `
    <label class="ms-lit-source"><input type="checkbox" data-lit-source="${esc(source)}" ${draft.databases.includes(source) ? "checked" : ""}/><span><b>${esc(label)}</b><small>${esc(hint)}</small></span></label>`).join("");
  const resultRows = (check?.results || []).map((item) => {
    const [style, label] = LIT_STATUS_STYLE[item.status] || ["is-error", item.status];
    return `<li><b>${esc(item.label || item.source)}</b><span class="ms-chip ${style}">${esc(label)}</span><small>${esc(item.detail || "")}${item.http_status ? ` · HTTP ${esc(item.http_status)}` : ""}</small></li>`;
  }).join("");
  const emailState = lit.unpaywall_enabled ? "Provided" : "Not provided";
  return `<article class="cmp-card ms-literature" id="literature-settings">
    <div class="cmp-card-head"><h2>Literature services</h2>${litNetworkChip(lit)}</div>
    <p class="cmp-card-note">These settings apply to new Research Landscapes. Saving changes is local. Select Check literature services to test connectivity. Reusing a landscape skips literature retrieval.</p>
    ${(lit.errors || []).length ? `<ul class="cmp-missing">${lit.errors.map((text) => `<li>${esc(text)}</li>`).join("")}</ul>` : ""}
    <div class="ms-lit-grid">
      <div class="ms-lit-col">
        <b class="ms-lit-sub">Retrieval sources and years</b>
        <div class="ms-lit-sources">${sourceRows}</div>
        <div class="cmp-numbers">
          <label class="cmp-field"><span>Start year</span><input type="number" min="1800" data-lit-field="start_year" value="${esc(draft.start_year)}"/></label>
          <label class="cmp-field"><span>End year</span><input type="number" max="2100" data-lit-field="end_year" value="${esc(draft.end_year)}"/></label>
        </div>
        <p class="ms-hint">Each new Research Landscape uses the selected sources and publication years.</p>
        <b class="ms-lit-sub">Unpaywall contact email (optional)</b>
        <input type="email" data-lit-field="unpaywall_email" ${draft.clear_email ? "disabled" : ""} value="${esc(draft.clear_email ? "" : draft.unpaywall_email)}" placeholder="Used for open-access lookup; leave empty to skip it"/>
        <label class="ms-toggle"><input type="checkbox" data-lit-clear-email ${draft.clear_email ? "checked" : ""}/><span>Clear the saved email and disable the environment fallback</span></label>
        <p class="ms-hint">Current status: ${esc(emailState)}${lit.unpaywall_origin === "environment" ? " (from UNPAYWALL_EMAIL)" : ""}. Unpaywall requires a contact email for full-text requests.</p>
      </div>
      <div class="ms-lit-col">
        <b class="ms-lit-sub">Literature service credentials</b>
        ${LIT_KEYS.map(([source, label, hint, env]) => litKeyRow(source, label, hint, env, lit, draft)).join("")}
      </div>
    </div>
    ${canManage ? `<div class="ms-lit-actions">
      <button class="cmp-button" data-ms-action="lit-save" ${modelState.busy ? "disabled" : ""}>${modelState.busy === "save" ? "Saving…" : "Save literature settings"}</button>
      <button class="cmp-button is-quiet" data-ms-action="lit-check" ${modelState.litChecking || modelState.busy ? "disabled" : ""}>${modelState.litChecking ? "Checking…" : "Check literature services"}</button>
      ${modelState.litDirty ? '<span class="ms-chip is-warn">Unsaved changes</span>' : ""}
    </div>
    <p class="ms-hint">Saving invalidates previous connectivity results. An in-flight check cannot overwrite newly saved settings.</p>`
      : '<p class="ms-hint">Only local administrators can edit literature settings.</p>'}
    ${check ? `<div class="ms-lit-result" data-lit-check>
      <div class="ms-catalog-head"><b>Latest check results</b><span class="ms-catalog-time">Checked at ${esc(formatStamp(check.checked_at))}</span></div>
      <ul class="ms-lit-status">${resultRows}</ul>
      ${check.partial ? `<p class="ms-catalog-warn">${esc(check.warning || "Only some selected sources are accessible; candidate coverage may be limited.")}</p>` : ""}
      <p class="ms-hint">Unpaywall: ${check.unpaywall?.enabled ? "Email provided; not checked separately here (open-access lookup occurs during paper download)." : "Not provided; this run will not query Unpaywall."}</p>
      <p class="ms-hint">${esc(check.note || "")}</p>
      <p class="ms-hint">The check tests connectivity. Full-text availability and landscape construction depend on the papers retrieved.</p>
    </div>` : ""}
    <ul class="ms-help">
      <li>API keys do not grant access to paywalled papers.</li>
      <li>If anonymous requests are rate limited, retry later or add an API key.</li>
      <li>Saved settings override OPENALEX_API_KEY, S2_API_KEY, IEEE_API_KEY, and UNPAYWALL_EMAIL. Clearing a value here keeps the corresponding environment setting disabled.</li>
    </ul>
  </article>`;
}

export function resetLiteratureDraft() {
  modelState.litDraft = null;
  modelState.litDirty = false;
}

export function literatureSummary(lit) {
  return {
    databases: lit?.databases || [],
    database_labels: lit?.database_labels || [],
    start_year: lit?.start_year ?? null,
    end_year: lit?.end_year ?? null,
    credentials: lit?.credentials || {},
    unpaywall_enabled: Boolean(lit?.unpaywall_enabled),
    errors: lit?.errors || [],
    check: lit?.check || null,
  };
}

export function modelSettingsPage() {
  const data = modelState.data;
  if (modelState.loading && !data) return `<main class="page-shell ms-page"><div class="page-heading"><h1>Model connections</h1></div><div class="empty-state"><span>◌</span><p>Loading local model connections.</p></div></main>`;
  if (!data) return `<main class="page-shell ms-page"><div class="page-heading"><h1>Model connections</h1></div><div class="empty-state"><span>!</span><p>${esc(modelState.error || "Model connections unavailable.")}</p><button class="primary" data-ms-action="refresh">Retry</button></div></main>`;
  const canManage = Boolean(data.management_enabled);
  const credentials = data.credentials || [];
  const active = credentials.filter((item) => item.active);
  return `<main class="page-shell ms-page">
    <div class="page-heading">
      <div><span class="eyebrow">LOCAL ADMINISTRATION</span><h1>Model connections</h1><p>Connect to OpenAI-compatible services and choose a model for each assessment dimension. The server stores the keys separately from task settings.</p></div>
      <div class="button-group"><button class="quiet" data-ms-action="refresh">Refresh</button></div>
    </div>
    ${modelState.notice ? `<p class="cmp-notice">${esc(modelState.notice)}</p>` : ""}
    <section class="ms-banner ${canManage ? "is-on" : "is-off"}">
      <b>${canManage ? "Local administration available" : "Read-only view"}</b>
      <p>${canManage ? `Add, edit, or disable connections, fetch model catalogs, and test selected models. Address:  ${esc(data.admin_base)} binds only to loopback and is inaccessible to LAN or public visitors.` : "Only local administrators can edit shared credentials. Remote visitors can select saved connections by name."}</p>
    </section>
    <article class="cmp-card">
      <div class="cmp-card-head"><h2>Model connections</h2><span class="cmp-phase">${active.length} of ${credentials.length} enabled</span></div>
      <p class="cmp-card-note">Choose connections by name. Each has its own model catalog, even when several keys share the same service URL.</p>
      <div class="ms-cred-list">${credentials.length ? credentials.map(credentialRow).join("") : '<p class="ms-empty">No saved connections. Dimensions can still use service defaults.</p>'}</div>
      ${canManage && modelState.editing !== "__new" ? `<button class="cmp-button is-quiet" data-ms-action="new">+ Add connection</button>` : ""}
      ${newForm()}
    </article>
    ${defaultsCard()}
    ${literatureCard()}
    <article class="cmp-card">
      <div class="cmp-card-head"><h2>Usage notes</h2></div>
      <ul class="ms-help">
        <li>Saving a connection is local. Fetching a catalog lists the models offered by the service. Test a selected model to verify that it responds.</li>
        <li>If a refresh fails, the previous catalog remains available. A successful refresh can return an empty catalog.</li>
        <li>After changing the URL or API key, refresh the catalog and test the connection again. Manually added model IDs are preserved.</li>
        <li>When switching connections, select the model again.</li>
        <li>If the connection is disabled or the key is invalid, the run stops with an error.</li>
        <li>Each run records its connection name, model, and service URL. Renaming or disabling a connection does not change history.</li>
        <li>Each model role includes a recommendation on the assessment setup page.</li>
      </ul>
    </article>
  </main>`;
}

export function initModelSettings(hooks) {
  document.addEventListener("input", (event) => {
    const element = event.target;
    if (element.dataset?.msInput && modelState.draft) {
      const key = element.dataset.msInput;
      modelState.draft[key] = element.type === "checkbox" ? element.checked : element.value;
    }
    if (element.hasAttribute?.("data-ms-search")) modelState.search = element.value;
    if (element.hasAttribute?.("data-ms-manual")) modelState.manualModel = element.value;
    if (element.dataset?.litField && modelState.litDraft) {
      modelState.litDraft[element.dataset.litField] = element.value;
      modelState.litDirty = true;
    }
    if (element.dataset?.litKey && modelState.litDraft) {
      modelState.litDraft.keys[element.dataset.litKey] = element.value;
      modelState.litDirty = true;
    }
  });

  document.addEventListener("change", (event) => {
    const element = event.target;
    if (element.dataset?.msInput === "active" && modelState.draft) modelState.draft.active = element.checked;
    if (!modelState.litDraft) return;
    if (element.dataset?.litSource) {
      const source = element.dataset.litSource;
      const set = new Set(modelState.litDraft.databases);
      if (element.checked) set.add(source); else set.delete(source);
      modelState.litDraft.databases = [...set];
      modelState.litDirty = true;
    }
    if (element.dataset?.litClearKey) {
      modelState.litDraft.clear_keys[element.dataset.litClearKey] = element.checked;
      modelState.litDirty = true;
    }
    if (element.hasAttribute?.("data-lit-clear-email")) {
      modelState.litDraft.clear_email = element.checked;
      modelState.litDirty = true;
    }
  });

  document.addEventListener("click", async (event) => {
    const button = event.target.closest("button");
    if (!button?.dataset?.msAction) return;
    const action = button.dataset.msAction;
    const row = button.closest("[data-credential]");
    const cid = row?.dataset.credential || "";
    const data = modelState.data;
    const run = async (fn, message) => {
      modelState.busy = "save";
      hooks.render();
      try {
        await fn();
        modelState.notice = message;
        await loadModelSettings(true);
        hooks.render();
        hooks.reloadTaskViews?.();
      } catch (error) {
        modelState.notice = error.message;
        hooks.render();
      } finally {
        modelState.busy = "";
        hooks.render();
      }
    };

    if (action === "refresh") {
      modelState.data = null;
      await loadModelSettings(true);
      hooks.render();
      return;
    }
    if (action === "new") {
      modelState.editing = "__new";
      modelState.draft = draftFor(null);
      hooks.render();
      return;
    }
    if (action === "cancel-edit") {
      modelState.editing = "";
      modelState.draft = null;
      hooks.render();
      return;
    }
    if (action === "edit") {
      const item = (data?.credentials || []).find((credential) => credential.id === cid);
      modelState.editing = cid;
      modelState.draft = draftFor(item);
      hooks.render();
      return;
    }
    if (action === "toggle") {
      const enabled = button.dataset.active === "1";
      delete modelState.tests[cid];
      await run(() => updateModelCredential(cid, { active: enabled }),
        enabled ? "Connection enabled." : "Connection disabled; historical runs remain accessible.");
      return;
    }
    if (action === "save-new") {
      const draft = modelState.draft || {};
      await run(async () => {
        await createModelCredential({ name: draft.name, base_url: draft.base_url, api_key: draft.api_key });
        modelState.editing = "";
        modelState.draft = null;
      }, "Connection saved. The key remains on the backend. Fetch its models or add one manually.");
      return;
    }
    if (action === "save-edit") {
      const draft = modelState.draft || {};
      // Saving a new address or key invalidates the previous verdict.
      if (String(draft.base_url || "").trim() !== (data?.credentials || []).find((item) => item.id === cid)?.base_url
          || String(draft.api_key || "").trim()) delete modelState.tests[cid];
      const payload = { name: draft.name, base_url: draft.base_url, active: draft.active !== false };
      if (String(draft.api_key || "").trim()) payload.api_key = draft.api_key;
      await run(async () => {
        await updateModelCredential(cid, payload);
        modelState.editing = "";
        modelState.draft = null;
      }, "Connection updated. Fetch the model list again after changing the URL or key.");
      return;
    }
    if (action === "refresh-models") {
      const seq = (modelState.refreshSeq[cid] || 0) + 1;
      modelState.refreshSeq[cid] = seq;
      modelState.refreshing[cid] = true;
      modelState.notice = "";
      hooks.render();
      try {
        const result = await refreshCredentialModels(cid);
        if (modelState.refreshSeq[cid] !== seq) return;
        modelState.notice = result.ok ? `${result.detail}${result.count ? `( from ${result.endpoint})` : ""}`
          : `Could not fetch model list: ${result.detail}`;
      } catch (error) {
        if (modelState.refreshSeq[cid] !== seq) return;
        modelState.notice = `Could not fetch model list: ${error.message}`;
      } finally {
        if (modelState.refreshSeq[cid] === seq) modelState.refreshing[cid] = false;
        // The backend persists failures. Reload to display the catalog status, error, and retained previous catalog.
        await loadModelSettings(true);
        hooks.render();
        hooks.reloadTaskViews?.();
      }
      return;
    }
    if (action === "manual-toggle") {
      modelState.manualFor = modelState.manualFor === cid ? "" : cid;
      modelState.manualModel = "";
      hooks.render();
      return;
    }
    if (action === "manual-add") {
      const model = String(modelState.manualModel || "").trim();
      if (!model) { hooks.toast("Enter the model ID to add."); return; }
      modelState.adding[cid] = true;
      hooks.render();
      try {
        await addCredentialModel(cid, model);
        modelState.notice = `Added ${model}. It will remain in the catalog after refreshes.`;
        modelState.manualFor = "";
        modelState.manualModel = "";
      } catch (error) {
        modelState.notice = `Could not add model: ${error.message}`;
      } finally {
        modelState.adding[cid] = false;
        await loadModelSettings(true);
        hooks.render();
        hooks.reloadTaskViews?.();
      }
      return;
    }
    if (action === "lit-save") {
      const draft = modelState.litDraft;
      if (!draft) return;
      const payload = litPayload(draft);
      if (!payload.databases.length) { hooks.toast("Select at least one retrieval source."); return; }
      modelState.busy = "save";
      hooks.render();
      try {
        await saveLiteratureSettings(payload);
        // Rebuild the draft from backend data after saving; old check results have been invalidated.
        modelState.litDraft = null;
        modelState.litDirty = false;
        modelState.notice = "Literature settings saved. Previous connectivity results are invalid; select Check literature services.";
      } catch (error) {
        modelState.notice = `Could not save literature settings: ${error.message}`;
      } finally {
        modelState.busy = "";
        await loadModelSettings(true);
        hooks.render();
        hooks.reloadTaskViews?.();
      }
      return;
    }
    if (action === "lit-check") {
      const seq = ++modelState.litSeq;
      modelState.litChecking = true;
      modelState.notice = "";
      hooks.render();
      try {
        const report = await checkLiteratureSettings();
        if (seq !== modelState.litSeq) return; // Ignore stale responses if the user changes settings during a check.
        modelState.notice = report.config_changed
          ? "Settings changed during the check, so its result was not saved. Run the check again."
          : report.available
            ? `${report.partial ? "Some retrieval sources are accessible; candidate coverage may be limited." : "Selected sources passed the check; this does not guarantee enough full texts."}`
            : "All selected sources failed. Construction will stop before model calls. Resolve the reported issues and retry.";
      } catch (error) {
        if (seq !== modelState.litSeq) return;
        modelState.notice = `Literature-service check failed: ${error.message}`;
      } finally {
        if (seq === modelState.litSeq) modelState.litChecking = false;
        await loadModelSettings(true);
        hooks.render();
        hooks.reloadTaskViews?.();
      }
      return;
    }
    if (action === "test") {
      const input = document.querySelector(`[data-ms-test-model="${cid}"]`);
      const model = String(input?.value || "").trim();
      if (!model) { hooks.toast("Enter the model ID to test."); return; }
      modelState.busy = "test";
      modelState.tests[cid] = { ...(modelState.tests[cid] || {}), model };
      hooks.render();
      try {
        const result = await testModelCredential(cid, model);
        modelState.tests[cid] = { model, ok: Boolean(result.ok), detail: `${result.detail || ""}${result.status ? `(HTTP ${result.status})` : ""}`, status: result.status };
      } catch (error) {
        modelState.tests[cid] = { model, ok: false, detail: error.message };
      } finally {
        modelState.busy = "";
        await loadModelSettings(true);
        hooks.render();
      }
    }
  });
}

export function defaultsPayload(composer) {
  const payload = {};
  const value = (selection) => ({ credential_id: selection?.credential_id || "", model: selection?.model || "" });
  const selected = (id) => Boolean(composer.directions[id]?.enabled);
  // Only directions the user actually selected in this task may be written as
  // defaults; an unselected direction must never overwrite another default.
  if (selected("fidelity") && composer.directions.fidelity.llm?.save_default) payload.fidelity = value(composer.directions.fidelity.llm);
  const effectiveness = composer.directions.effectiveness;
  if (selected("effectiveness") && !(effectiveness.mode === "plan" && effectiveness.offline === true) && effectiveness.llm?.save_default) payload.effectiveness = value(effectiveness.llm);
  const novelty = composer.directions.novelty;
  if (selected("novelty") && novelty.save_default) {
    payload["novelty.reasoning"] = value(novelty.reasoning);
    if (novelty.mode === "build") payload["novelty.construction"] = value(novelty.construction);
  }
  return payload;
}

export async function persistDefaults(composer) {
  const payload = defaultsPayload(composer);
  if (!Object.keys(payload).length) return "";
  try {
    await saveModelDefaults(payload);
    modelState.data = null;
    return "Saved as defaults for this dimension.";
  } catch (error) {
    return `Defaults were not saved: ${error.message}`;
  }
}
