// Deterministic checks for the composer defaults/readiness logic.
// Run: node verification/model-defaults-check.mjs
globalThis.window = { RESEARCH_EVA_API_BASE: "/api" };

const { applyModelDefaults, defaultsPayload } = await import("../plan5/model-settings.js");
const { modelErrors, serviceDefaultWarnings } = await import("../plan5/composer.js");

const checks = [];
const assert = (condition, message) => {
  if (!condition) throw new Error(message);
  checks.push(message);
};

const selection = (credential_id = "", model = "") => ({ credential_id, model, needs_confirm: false, save_default: true, tested: "" });
function makeComposer() {
  return {
    directions: {
      fidelity: { enabled: true, mode: "presence", llm: selection() },
      effectiveness: { enabled: true, mode: "paper", execution_confirmed: false, llm: selection() },
      novelty: {
        enabled: false, mode: "reuse", input: "paper",
        idea: { title: "", problem_text: "", solution_text: "" }, domain: "",
        min_papers: 10, max_papers: 30, max_candidates: 120,
        reasoning: selection(), construction: selection(), save_default: true,
      },
    },
    models: { credentials: [{ id: "cred_1", name: "Gateway", active: true, key_set: true }] },
    modelTests: {},
    slots: {},
    entries: new Map(),
    runtime: null,
  };
}

// 1. A saved service-default address with a typed model name comes back.
const restored = makeComposer();
applyModelDefaults(restored, { defaults: { fidelity: { credential_id: "", model: "fd-service-model" } } });
assert(restored.directions.fidelity.llm.model === "fd-service-model", "Default service URL＋Manually entered model default is restored");
assert(restored.directions.fidelity.llm.credential_id === "", "Restored service default has no credential reference");

// 2. Saving defaults from a task only writes the selected direction.
const saving = makeComposer();
saving.directions.fidelity.enabled = false;
saving.directions.fidelity.llm = selection("", "must-not-be-written");
saving.directions.effectiveness.llm = selection("cred_1", "eff-model");
const payload = defaultsPayload(saving);
assert(JSON.stringify(Object.keys(payload)) === JSON.stringify(["effectiveness"]), "Unselected modules do not update defaults");
assert(payload.effectiveness.model === "eff-model", "Selected modules save their current choices");

// 3. A service-default direction is judged by the backend's readiness, not skipped.
const missing = makeComposer();
missing.runtime = { profiles: { "fidelity:presence": { configured: false, missing: ["Missing  FIDELITY_BASE_URL  or  OPENAI_BASE_URL；Blocked; the fidelity module fallback gateway will not be used"] } } };
const missingErrors = modelErrors(missing, "fidelity");
assert(missingErrors.some((text) => text.includes("Service defaults") && text.includes("FIDELITY_BASE_URL")), "Missing service defaults are reported per module");

const ready = makeComposer();
ready.runtime = { profiles: { "fidelity:presence": { configured: true, missing: [] } } };
assert(modelErrors(ready, "fidelity").length === 0, "Complete service defaults produce no missing-setting warning");

const explicit = makeComposer();
explicit.directions.fidelity.llm = selection("cred_1", "model-x");
explicit.runtime = { profiles: { "fidelity:presence": { configured: false, missing: ["Missing  FIDELITY_BASE_URL"] } } };
assert(modelErrors(explicit, "fidelity").length === 0, "Explicit credentials are unaffected by missing service defaults");

// 4. The summary note only covers directions that really use the service default.
const summary = makeComposer();
summary.directions.fidelity.enabled = false;
summary.directions.effectiveness.llm = selection("cred_1", "eff-model");
summary.runtime = {
  profiles: {
    "fidelity:presence": { configured: false, missing: ["Missing  FIDELITY_BASE_URL  or  OPENAI_BASE_URL"] },
    "effectiveness:paper": { configured: false, missing: ["Missing  EFFECTIVENESS_BASE_URL  or  OPENAI_BASE_URL"] },
  },
};
assert(serviceDefaultWarnings(summary).length === 0, "Explicit credentials do not trigger unused-default warnings");
const summaryDefault = makeComposer();
summaryDefault.directions.fidelity.enabled = false;
summaryDefault.runtime = summary.runtime;
assert(JSON.stringify(serviceDefaultWarnings(summaryDefault)) === JSON.stringify(["effectiveness"]), "Only modules using service defaults enter the warning summary");

console.log(JSON.stringify({ checks }, null, 2));
