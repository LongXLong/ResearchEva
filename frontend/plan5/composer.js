import { labels, materialErrors, noveltyManualIdeaRequired, noveltyNeedsPaper, noveltySeedFromPaper } from "./modules.js";
import { createEvaluation, getRuntimeReadiness, inspectPackage, startSavedEvaluation, testModelCredential, uploadPackage } from "./api.js";
import { applyModelDefaults, connectionModels, credentialName, modelState, persistDefaults } from "./model-settings.js";
import { CODE_SUFFIXES, LIMITS, buildZip, commonWrapper, detectRoots, expandArchive, findSpaceRoot, formatBytes, normalizeEntryPath, readCodeFolder, readSpaceFolder, suffixOf, unsafePathReason } from "./zip.js";

const esc = (value) => String(value ?? "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;").replaceAll("'", "&#39;");
const baseName = (path) => String(path || "").split("/").pop() || "";
const SERVICE_DEFAULT = "Use service defaults (environment variables)";
// Folder selection uses  webkitdirectory（Chromium/Firefox  both support it.）；Browsers without support are instructed to use  ZIP。
const FOLDER_PICK_SUPPORTED = typeof document !== "undefined" && "webkitdirectory" in document.createElement("input");
const selectionNew = () => ({ credential_id: "", model: "", needs_confirm: false, save_default: true, tested: "" });

export const DIRECTION_ORDER = ["fidelity", "effectiveness", "novelty"];
export const DIRECTION_META = {
  fidelity: { index: "01", name: "Code Fidelity", full: labels.fidelity, hint: "Step-level alignment and discrepancy evidence between the paper algorithm and its implementation." },
  effectiveness: { index: "02", name: "Idea Effectiveness", full: labels.effectiveness, hint: "Assess whether the validation design supports the research claims." },
  novelty: { index: "03", name: "Idea Novelty", full: labels.novelty, hint: "Compare problems, solutions, and contribution links within a frozen Research Landscape." },
};
// Recommend one model type per independently selectable role; covered stages explain its purpose.
const MODEL_ROLE_GUIDE = {
  "fidelity.llm": {
    type: "High-capability model", cls: "is-strong",
    stages: "Paper algorithm reconstruction, code retrieval, claim verification, and Capability Block scoring",
    why: "Choose a model that can understand papers and code and accurately link implementation to evidence.",
  },
  "effectiveness.llm": {
    type: "Reasoning model", cls: "is-reasoning",
    stages: "Research  idea  extraction, validation planning, experiment extraction, and coverage assessment",
    why: "Prioritize multi-step reasoning for experimental design, baselines, ablations, and claim-coverage assessment.",
  },
  "novelty.reasoning": {
    type: "Reasoning model", cls: "is-reasoning",
    stages: "Taxonomy design and auditing, / alignment, semantic matching, contribution-link verification, and test-paper extraction (depending on mode)",
    why: "Prioritize reasoning and evidence assessment for landscape organization and taxonomy/relation review.",
  },
  "novelty.construction": {
    type: "Balanced model", cls: "is-mid",
    stages: "Scope definition, retrieval planning, paper extraction, candidate screening, and classification",
    why: "Balance comprehension, reliable structured output, speed, and cost for batch processing.",
  },
};
export const SLOT_META = {
  paper: { label: "Paper PDF", accept: ".pdf", suffixes: [".pdf"], prefix: "paper", shared: true, hint: "This task shares one paper across all three dimensions." },
  proposal: { label: "Research proposal", accept: ".md,.txt,.json", suffixes: [".md", ".txt", ".json"], prefix: "proposal", hint: "The integration layer accepts  .md, .txt, .json  proposal files." },
  code: { label: "Source code", accept: ".zip", suffixes: [".zip"], prefix: "code", archive: true, folder: true, hint: "Select  ZIP  or select a source folder directly. Relative paths are preserved. Dependency and cache directories such as  .git, .hg, .svn, node_modules, .venv, venv, __pycache__  are ignored by exact directory name, as are system files such as  .DS_Store ." },
  space: { label: "Frozen Research Landscape", accept: ".zip", suffixes: [".zip"], prefix: "space", archive: true, folder: true, hint: "Select  ZIP  or a landscape folder. The same directory must contain  problem_taxonomy.json, solution_taxonomy.json  and  contribution_edges.json." },
};
const EFFECTIVENESS_MODES = [
  ["paper", "Assess paper", "System validation requirements → Reported experiments → Coverage assessment"],
  ["plan", "Generate evaluation plan", "Generate a validation plan without executing uploaded code"],
  ["execute", "Generate and execute scripts", "Requires an isolated executor"],
];

export function createComposer() {
  return {
    name: "",
    directions: {
      fidelity: { enabled: false, mode: "presence", llm: selectionNew() },
      effectiveness: { enabled: false, mode: "paper", execution_confirmed: false, llm: selectionNew() },
      novelty: { enabled: false, mode: "reuse", input: "paper", idea_source: "paper", reuse_run_id: "", idea: { title: "", problem_text: "", solution_text: "" }, domain: "", min_papers: 10, max_papers: 30, max_candidates: 120, reasoning: selectionNew(), construction: selectionNew(), save_default: true },
    },
    models: null,
    modelsError: "",
    modelTests: {},
    slots: { paper: null, proposal: null, code: null, space: null },
    entries: new Map(),
    configured: false,
    importInfo: null,
    runtime: null,
    upload: { phase: "idle", error: "", package_path: "", inspection: null, count: 0, size: 0 },
    dirty: false,
    busy: "",
    confirm: null,
    notice: "",
    entering: "",
  };
}

export function requiredSlots(directions) {
  const need = new Set();
  if (directions.fidelity.enabled) { need.add("paper"); need.add("code"); }
  if (directions.effectiveness.enabled) {
    if (directions.effectiveness.mode === "paper") need.add("paper");
    else { need.add("proposal"); if (directions.effectiveness.mode === "execute") need.add("code"); }
  }
  if (directions.novelty.enabled) {
    if (noveltyNeedsPaper(directions.novelty)) need.add("paper");
    if (directions.novelty.mode === "reuse") need.add("space");
  }
  return need;
}

export function slotUsers(key, directions) {
  const need = requiredSlots(directions);
  if (!need.has(key)) return [];
  return DIRECTION_ORDER.filter((id) => {
    if (!directions[id].enabled) return false;
    if (key === "paper") return id === "fidelity" || (id === "effectiveness" && directions.effectiveness.mode === "paper") || (id === "novelty" && noveltyNeedsPaper(directions.novelty));
    if (key === "proposal") return id === "effectiveness" && directions.effectiveness.mode !== "paper";
    if (key === "code") return id === "fidelity" || (id === "effectiveness" && directions.effectiveness.mode === "execute");
    if (key === "space") return id === "novelty" && directions.novelty.mode === "reuse";
    return false;
  });
}

export function composerInputs(composer) {
  const need = requiredSlots(composer.directions);
  const inputs = {};
  if (need.has("paper") && composer.slots.paper?.path) inputs.paper = composer.slots.paper.path;
  if (need.has("proposal") && composer.slots.proposal?.path) inputs.proposal = composer.slots.proposal.path;
  if (need.has("code") && composer.slots.code?.root) inputs.code_root = composer.slots.code.root;
  return inputs;
}

export function composerConfig(composer) {
  const { fidelity, effectiveness, novelty } = composer.directions;
  // Include manual  idea  text only when that source is selected; old values must not be submitted after switching sources.
  const needsIdea = noveltyManualIdeaRequired(novelty);
  const pick = (selection) => ({ credential_id: selection?.credential_id || "", model: selection?.model || "" });
  return {
    fidelity: { enabled: fidelity.enabled, mode: "presence", llm: pick(fidelity.llm) },
    effectiveness: {
      enabled: effectiveness.enabled,
      mode: effectiveness.mode,
      llm: pick(effectiveness.llm),
      ...(effectiveness.mode === "execute" ? { execution_confirmed: Boolean(effectiveness.execution_confirmed) } : {}),
    },
    novelty: {
      enabled: novelty.enabled,
      mode: novelty.mode,
      input: novelty.input,
      idea_source: novelty.mode === "build" ? novelty.idea_source || "manual" : "manual",
      space_path: novelty.enabled && novelty.mode === "reuse" ? composer.slots.space?.root || "" : "",
      reuse_run_id: "",
      idea: needsIdea ? { ...novelty.idea } : { title: "", problem_text: "", solution_text: "" },
      domain: novelty.mode === "build" ? novelty.domain : "",
      min_papers: Number(novelty.min_papers) || 10,
      max_papers: Number(novelty.max_papers) || 30,
      max_candidates: Number(novelty.max_candidates) || 120,
      reasoning: pick(novelty.reasoning),
      construction: novelty.mode === "build" ? pick(novelty.construction) : { credential_id: "", model: "" },
    },
  };
}

export function executionAvailable(composer) {
  return composer.runtime?.execution?.available === true;
}

export function setModelSettings(composer, data) {
  composer.models = data || null;
  composer.modelsError = data ? "" : "Model connections are temporarily unavailable. Service defaults will be used.";
  applyModelDefaults(composer, data);
}

function selectionOf(composer, id, role = "llm") {
  return id === "novelty" ? composer.directions.novelty[role] : composer.directions[id].llm;
}

function credentialOf(composer, selection) {
  if (!selection?.credential_id) return null;
  return (composer.models?.credentials || []).find((item) => item.id === selection.credential_id) || null;
}

function modelRoles(composer, id) {
  if (id === "novelty") return composer.directions.novelty.mode === "build" ? ["reasoning", "construction"] : ["reasoning"];
  return ["llm"];
}

export function modelErrors(composer, id, role = "llm", { enabledOnly = true } = {}) {
  const direction = composer.directions[id];
  if (enabledOnly && !direction.enabled) return [];
  if (id === "novelty" && role === "construction" && direction.mode !== "build") return [];
  const selection = selectionOf(composer, id, role);
  if (!selection?.credential_id) return serviceDefaultModelErrors(composer, id, role);
  const errors = [];
  if (!composer.models) return ["Model connections have not loaded. The selected connection cannot be confirmed; service defaults remain available"];
  const credential = credentialOf(composer, selection);
  const label = role === "construction" ? "Construction model" : role === "reasoning" ? "Reasoning model" : "Model settings";
  if (!credential) errors.push(`${label}: The selected connection no longer exists. Select another`);
  else {
    if (!credential.active) errors.push(`${label}: The selected connection ${credential.name} is disabled. Select another`);
    if (!credential.key_set) errors.push(`${label}: The selected connection ${credential.name} has no usable API key`);
    if (!String(selection.model || "").trim()) errors.push(`${label}: Connection selected${credential.name}, Confirm the model name again`);
  }
  return errors;
}

// Service-default selections depend on the server environment, so the page
// asks the backend's own readiness instead of assuming “no credential = fine”.
function serviceDefaultModelErrors(composer, id, role) {
  if (!composer.runtime) return [];
  const settings = composerConfig(composer)[id];
  const key = id === "novelty" ? `novelty:${settings.mode}:${settings.input}` : `${id}:${settings.mode}`;
  const profile = composer.runtime?.profiles?.[key];
  if (!profile || profile.configured !== false) return [];
  let missing = (profile.missing || []).map((text) => String(text)).filter(Boolean);
  if (id === "novelty" && composer.directions.novelty.mode === "build") {
    const construction = missing.filter((text) => text.includes("Construction"));
    missing = role === "construction" ? construction : missing.filter((text) => !text.includes("Construction"));
  }
  return missing.map((text) => `Service defaults: ${text}`);
}

// Directions that actually rely on the service environment and whose profile
// is missing settings.  Directions with an explicit credential are complete on
// their own and must not be reported here.
export function serviceDefaultWarnings(composer) {
  return DIRECTION_ORDER.filter((id) => composer.directions[id]?.enabled).filter((id) => (
    modelRoles(composer, id).some((role) => {
      const selection = selectionOf(composer, id, role);
      if (selection?.credential_id) return false;
      return serviceDefaultModelErrors(composer, id, role).length > 0;
    })
  ));
}

function modelStatusOf(composer, id, role = "llm") {
  const selection = selectionOf(composer, id, role) || {};
  const credential = credentialOf(composer, selection);
  if (!composer.models) return { text: "Model connection unavailable", tone: "warn" };
  if (!selection.credential_id) {
    const problems = serviceDefaultModelErrors(composer, id, role);
    const typed = String(selection.model || "").trim();
    return {
      text: problems.length ? `${typed ? `Default service URL · ${typed}` : "Service defaults"} · Configuration missing` : typed ? `Default service URL · ${typed}` : "Service defaults",
      tone: problems.length ? "warn" : "neutral",
    };
  }
  if (!credential) return { text: "Connection no longer exists", tone: "error" };
  if (!credential.active) return { text: "Connection disabled", tone: "error" };
  if (!String(selection.model || "").trim()) return { text: selection.needs_confirm ? "Connection changed; confirm the model" : "Model name required", tone: "warn" };
  const test = composer.modelTests[`${id}.${role}`];
  if (test?.ok) return { text: `Configured · Test passed ${test.model}`, tone: "ok" };
  if (test?.ok === false) return { text: "Configured · Test failed", tone: "error" };
  return { text: "Configured", tone: "ok" };
}

export function directionStatus(composer, id) {
  const inputs = composerInputs(composer);
  const config = composerConfig(composer);
  const errors = materialErrors({ [id]: config[id] }, inputs)[0]?.errors || [];
  const isolated = Object.fromEntries(DIRECTION_ORDER.map((key) => [key, { ...composer.directions[key], enabled: key === id }]));
  const unresolved = [...requiredSlots(isolated)].filter((key) => composer.slots[key]?.needsChoice || composer.slots[key]?.error);
  const environment = id === "effectiveness" && config.effectiveness.mode === "execute" && !executionAvailable(composer)
    ? [composer.runtime?.execution?.reason || "Script execution is unavailable"]
    : [];
  const model = modelRoles(composer, id).flatMap((role) => modelErrors(composer, id, role));
  return { errors, environment, unresolved, model, ready: !errors.length && !environment.length && !unresolved.length && !model.length };
}

export function ideaFilled(composer) {
  const idea = composer.directions.novelty.idea || {};
  return Boolean(idea.problem_text?.trim() || idea.solution_text?.trim());
}

export function ideaOnly(composer) {
  // Paper extraction does not package manual text; sidebar counts must match the submitted materials.
  if (noveltySeedFromPaper(composer.directions.novelty)) return false;
  return !composer.entries.size && ideaFilled(composer);
}

// Task creation requires an uploaded package. For a text-only  idea  assessment, submit the entered text as the material.
function ideaEntry(composer) {
  const { idea, domain } = composer.directions.novelty;
  const lines = [`# ${idea.title?.trim() || "Research  idea"}`, ""];
  if (domain?.trim()) lines.push(`Research area: ${domain.trim()}`, "");
  lines.push("## Research problem", "", idea.problem_text?.trim() || "", "", "## Research proposal", "", idea.solution_text?.trim() || "", "");
  const data = new TextEncoder().encode(lines.join("\n"));
  return { path: "idea/research_idea.md", data, size: data.length, lastModified: Date.now() };
}

export function composerBlockers(composer) {
  const blockers = [];
  const selected = DIRECTION_ORDER.filter((id) => composer.directions[id].enabled);
  const need = requiredSlots(composer.directions);
  if (!selected.length) blockers.push("Select at least one assessment dimension.");
  else if (!composer.entries.size && !ideaFilled(composer)) {
    blockers.push(need.size ? "Add at least one material file for the selected dimensions." : "Enter the research  idea  problem and solution first.");
  }
  for (const key of need) {
    const slot = composer.slots[key];
    if (slot?.error) blockers.push(`${SLOT_META[key].label}: ${slot.error}`);
    if (slot?.needsChoice) blockers.push(`${SLOT_META[key].label}: The package contains multiple candidates. Select one explicitly.`);
  }
  const novelty = composer.directions.novelty;
  if (novelty.enabled && novelty.mode === "build" && Number(novelty.min_papers) > Number(novelty.max_papers)) blockers.push("Novelty: the minimum paper count cannot exceed the maximum.");
  return blockers;
}

function protectedPaths(composer, exceptKey) {
  const keep = new Set();
  for (const [key, slot] of Object.entries(composer.slots)) {
    if (key === exceptKey || !slot) continue;
    if (slot.path) keep.add(slot.path);
    if (slot.root) keep.add(slot.root);
  }
  return keep;
}

function dropSlotEntries(composer, key) {
  const slot = composer.slots[key];
  if (!slot) return;
  const keep = protectedPaths(composer, key);
  const owned = new Set(slot.paths || []);
  for (const path of [...composer.entries.keys()]) {
    if (keep.has(path)) continue;
    const underRoot = slot.root && (path === slot.root || path.startsWith(`${slot.root}/`));
    const underKeepRoot = [...keep].some((value) => path.startsWith(`${value}/`));
    if (underKeepRoot) continue;
    if (owned.has(path) || underRoot) composer.entries.delete(path);
  }
}

function commitSlot(composer, key, slot, files = []) {
  dropSlotEntries(composer, key);
  for (const file of files) composer.entries.set(file.path, { path: file.path, data: file.data, size: file.size, lastModified: file.lastModified });
  composer.slots[key] = slot;
  composer.dirty = true;
  if (composer.upload.phase === "ready") composer.upload = { ...composer.upload, phase: "stale" };
}

function clearSlot(composer, key) {
  dropSlotEntries(composer, key);
  composer.slots[key] = null;
  composer.dirty = true;
  if (composer.upload.phase === "ready") composer.upload = { ...composer.upload, phase: "stale" };
}

function slotError(composer, key, message) {
  const previous = composer.slots[key];
  composer.slots[key] = { ...(previous || { origin: "local", name: "", paths: [], path: "", root: "", candidates: [] }), error: message, needsChoice: false };
}

function sameBytes(left, right) {
  if (!left || !right || left.length !== right.length) return false;
  for (let index = 0; index < left.length; index += 1) if (left[index] !== right[index]) return false;
  return true;
}

// Identical names do not imply identical content. Confirm any shared-material byte change; cancellation preserves all selections.
async function sharedReplace(composer, key, file, hooks) {
  const existing = composer.slots[key];
  const affected = slotUsers(key, composer.directions);
  if (!SLOT_META[key].shared || !existing?.path || !affected.length) return null;
  const current = composer.entries.get(existing.path);
  if (current && current.size === file.size) {
    composer.busy = key;
    hooks.render();
    const identical = sameBytes(current.data, new Uint8Array(await file.arrayBuffer()));
    composer.busy = "";
    if (identical) return null;
  }
  return { key, file, fileName: file.name, currentName: existing.name, affected, sameName: existing.name === file.name };
}

async function applyFile(composer, key, file, hooks) {
  const meta = SLOT_META[key];
  if (!meta || !file) return;
  const suffix = suffixOf(file.name);
  if (!meta.suffixes.includes(suffix)) {
    slotError(composer, key, `${meta.label}Only  ${meta.suffixes.join(", ")}  files are accepted; received  ${file.name}`);
    hooks.render();
    return;
  }
  if (file.size > LIMITS.compressed) {
    slotError(composer, key, `File  ${formatBytes(file.size)}  exceeds the  256 MiB  upload limit.`);
    hooks.render();
    return;
  }
  const unsafe = unsafePathReason(file.name);
  if (unsafe) {
    slotError(composer, key, `Invalid filename: ${unsafe}`);
    hooks.render();
    return;
  }
  composer.busy = key;
  hooks.render();
  try {
    if (!meta.archive) {
      const path = `${meta.prefix}/${normalizeEntryPath(file.name)}`;
      commitSlot(composer, key, {
        origin: "local", name: file.name, path, paths: [path], root: "", candidates: [], choices: [],
        needsChoice: false, confirmed: false, error: "", size: file.size, detail: formatBytes(file.size),
      }, [{ path, data: new Uint8Array(await file.arrayBuffer()), size: file.size, lastModified: file.lastModified }]);
      hooks.toast(`${meta.label}Selected : ${file.name}`);
    } else {
      const expanded = await expandArchive(file, { prefix: meta.prefix });
      const relatives = expanded.files.map((item) => item.relative);
      const notes = [`${expanded.files.length}  files`, formatBytes(expanded.expanded)];
      if (expanded.skippedLinks) notes.push(`Ignored  ${expanded.skippedLinks}  symbolic links`);
      if (key === "code") {
        const wrapper = commonWrapper(relatives);
        const root = wrapper ? `${meta.prefix}/${wrapper}` : meta.prefix;
        const sourceCount = expanded.files.filter((item) => CODE_SUFFIXES.has(suffixOf(item.path))).length;
        if (!sourceCount) throw new Error("No scannable source files were found in the archive(.py, .js, .ts, .go  and others).");
        if (wrapper) notes.push(`Top-level directory ${wrapper}`);
        notes.push(`${sourceCount}  source files`);
        commitSlot(composer, key, {
          origin: "local", name: file.name, path: "", paths: expanded.files.map((item) => item.path), root,
          candidates: detectRoots(expanded.files.map((item) => item.path), root), choices: [],
          needsChoice: false, confirmed: false, error: "", size: file.size, detail: notes.join(" · "),
        }, expanded.files);
      } else {
        const matches = findSpaceRoot(relatives);
        if (!matches.length) throw new Error("The frozen landscape is missing  problem_taxonomy.json, solution_taxonomy.json  or  contribution_edges.json.");
        const root = matches[0] ? `${meta.prefix}/${matches[0]}` : meta.prefix;
        notes.push(`Landscape directory ${root}`);
        commitSlot(composer, key, {
          origin: "local", name: file.name, path: "", paths: expanded.files.map((item) => item.path), root,
          candidates: matches.map((path) => ({ path: path ? `${meta.prefix}/${path}` : meta.prefix, markers: [], reason: "Both taxonomies and contribution links are present" })), choices: [],
          needsChoice: false, confirmed: false, error: "", size: file.size, detail: notes.join(" · "),
        }, expanded.files);
      }
      hooks.toast(`${meta.label}Expanded : ${file.name}`);
    }
  } catch (error) {
    slotError(composer, key, error.message);
    hooks.toast(`${meta.label}Read failed: ${error.message}`);
  } finally {
    composer.busy = "";
    hooks.render();
  }
}

// 「Select source folder」：Read browser-provided relative paths; replace existing source materials only after every check passes.
// Write read progress directly to the current  DOM， to avoid interrupting selection through rerendering. Failure or cancellation preserves existing materials.
async function applyMaterialFolder(composer, key, fileList, hooks) {
  const meta = SLOT_META[key];
  const items = fileList.map((file) => ({ file, relative: file.webkitRelativePath || file.name }));
  composer.busy = key;
  hooks.render();
  const progress = (done, total) => {
    const element = document.querySelector(`[data-cmp-progress="${key}"]`);
    if (element) element.textContent = `Reading ${meta.label} folder ${done} / ${total}  files…`;
  };
  try {
    const result = await (key === "space" ? readSpaceFolder : readCodeFolder)(items, { prefix: meta.prefix, onProgress: progress });
    const candidates = key === "space"
      ? result.spaceRoots.map((path) => ({ path: `${meta.prefix}/${path}`, markers: [], reason: "Both taxonomies and contribution links are present" }))
      : detectRoots(result.files.map((item) => item.path), `${meta.prefix}/${result.dirName}`);
    const root = key === "space" ? (candidates.length === 1 ? candidates[0].path : "") : (result.dirName ? `${meta.prefix}/${result.dirName}` : meta.prefix);
    const notes = [` folder ${result.dirName || "(Root)"}`, `${result.count}  files`, formatBytes(result.expanded), ...(key === "code" ? [`${result.sourceCount}  source files`] : [`${candidates.length}  landscape directories`])];
    if (result.ignored) notes.push(`Ignored  ${result.ignored}  items(${result.ignoredDirs.map(([name, count]) => `${name} ${count}`).join(", ")})`);
    commitSlot(composer, key, {
      origin: "local", name: result.dirName || `${meta.label} folder`, path: "", paths: result.files.map((item) => item.path), root,
      candidates, choices: [],
      needsChoice: key === "space" && candidates.length > 1, confirmed: false, error: "", size: result.expanded, detail: notes.join(" · "),
    }, result.files);
    hooks.toast(`${meta.label}Folder selected: : ${result.dirName}(${result.count}  files; ignored  ${result.ignored}  items)`);
  } catch (error) {
    slotError(composer, key, error.message);
    hooks.toast(`${meta.label}Folder read failed: ${error.message}`);
  } finally {
    composer.busy = "";
    hooks.render();
  }
}

function importedSlot(path, choices, extra = {}) {
  return {
    origin: "import", name: baseName(path), path, paths: path ? [path] : [], root: "",
    candidates: [], choices: choices || [], needsChoice: !path && (choices || []).length > 1,
    confirmed: Boolean(path), error: "", size: 0, detail: "From imported artifact package", ...extra,
  };
}

async function importPackage(composer, file, hooks) {
  composer.busy = "import";
  composer.notice = "";
  hooks.render();
  const localSlots = composer.slots;
  const localEntries = composer.entries;
  try {
    const expanded = await expandArchive(file, { prefix: "" });
    const upload = await uploadPackage(file);
    const inspection = await inspectPackage(upload.package_path);
    composer.entries = new Map(expanded.files.map((item) => [item.path, { path: item.path, data: item.data, size: item.size }]));
    composer.slots = { paper: null, proposal: null, code: null, space: null };
    composer.importInfo = { filename: file.name, count: expanded.files.length };
    composer.upload = { phase: "ready", error: "", package_path: upload.package_path, inspection, count: expanded.files.length, size: file.size };
    composer.dirty = false;
    const candidates = inspection.input_candidates || {};
    const documents = candidates.documents || [];
    if (documents.length) composer.slots.paper = importedSlot(documents.length === 1 ? documents[0] : "", documents);
    const codeCandidates = candidates.code_root_candidates || (candidates.code_roots || []).map((path) => ({ path, markers: [], reason: "Source overview" }));
    if (codeCandidates.length) {
      const root = codeCandidates.length === 1 ? codeCandidates[0].path : "";
      composer.slots.code = importedSlot("", [], {
        name: "Imported source directory", root, candidates: codeCandidates, choices: codeCandidates.map((item) => item.path),
        needsChoice: !root, confirmed: Boolean(root), paths: [], detail: `${codeCandidates.length}  candidate source directories`,
      });
    }
    const spaces = candidates.spaces || [];
    if (spaces.length) {
      const root = spaces.length === 1 ? spaces[0] : "";
      composer.slots.space = importedSlot("", [], {
        name: "Imported frozen landscape", root, candidates: spaces.map((path) => ({ path, markers: [], reason: "Both taxonomies and contribution links are present" })),
        choices: spaces, needsChoice: !root, confirmed: Boolean(root), paths: [], detail: "From imported artifact package",
      });
    }
    const excluded = new Set([...(candidates.code_roots || []), ...spaces]);
    const proposals = (candidates.proposals || []).filter((path) => ![...excluded].some((root) => root !== "." && (path === root || path.startsWith(`${root}/`))));
    if (proposals.length) composer.slots.proposal = importedSlot(proposals.length === 1 ? proposals[0] : "", candidates.proposals || []);
    const auto = [];
    if (!composer.configured) {
      if (composer.slots.paper?.path && composer.slots.code?.root) { composer.directions.fidelity.enabled = true; auto.push(DIRECTION_META.fidelity.name); }
      if (composer.slots.paper?.path) { composer.directions.effectiveness.enabled = true; composer.directions.effectiveness.mode = "paper"; auto.push(DIRECTION_META.effectiveness.name); }
    }
    const kept = [];
    for (const [key, slot] of Object.entries(localSlots)) {
      if (slot?.origin !== "local" || !(slot.path || slot.root)) continue;
      composer.slots[key] = slot;
      for (const [path, entry] of localEntries) {
        if ((slot.paths || []).includes(path) || (slot.root && (path === slot.root || path.startsWith(`${slot.root}/`)))) composer.entries.set(path, entry);
      }
      kept.push(SLOT_META[key].label);
    }
    if (kept.length) { composer.dirty = true; composer.upload = { ...composer.upload, phase: "stale" }; }
    if (!composer.name) composer.name = file.name.replace(/\.zip$/i, "");
    const filled = Object.keys(SLOT_META).filter((key) => composer.slots[key] && (composer.slots[key].path || composer.slots[key].root));
    const materialNote = `Restored materials: ${filled.length ? filled.map((key) => SLOT_META[key].label).join(", ") : "No usable materials found in the package"}.`;
    composer.notice = `Imported  ${file.name},  identified  ${expanded.files.length}  files.`
      + (auto.length ? `Selected dimensions based on detected materials: : ${auto.join(", ")}. Other dimensions can be selected manually.`
        : `${composer.configured ? "Your selected dimensions and modes were retained; only " : ""}${materialNote}`)
      + (kept.length ? `Locally selected  ${kept.join(", ")}  remain unchanged and will be repackaged with the imported materials when saved.` : "");
    hooks.toast("Artifact package imported and scanned.");
  } catch (error) {
    composer.upload = { ...composer.upload, phase: composer.upload.package_path ? composer.upload.phase : "error", error: error.message };
    hooks.toast(`Import failed: ${error.message}`);
  } finally {
    composer.busy = "";
    hooks.render();
  }
}

// After upload, use the integration-layer scan to confirm that the  code_root /  landscape directory exists.
function reconcile(composer, inspection) {
  const candidates = inspection.input_candidates || {};
  const paper = composer.slots.paper;
  if (paper?.path) {
    const found = (candidates.documents || []).includes(paper.path);
    paper.confirmed = found;
    paper.error = found ? "" : `The scan found no paper in the package: ${paper.path}`;
  }
  const proposal = composer.slots.proposal;
  if (proposal?.path) {
    const found = (candidates.proposals || []).includes(proposal.path);
    proposal.confirmed = found;
    proposal.error = found ? "" : `The scan found no proposal in the package: ${proposal.path}`;
  }
  const code = composer.slots.code;
  if (code) {
    const all = candidates.code_root_candidates || (candidates.code_roots || []).map((path) => ({ path, markers: [], reason: "Source overview" }));
    const scoped = code.origin === "local" ? all.filter((item) => item.path === "code" || item.path.startsWith("code/")) : all;
    if (scoped.length) code.candidates = scoped;
    const paths = (code.candidates || []).map((item) => item.path);
    if (paths.includes(code.root)) code.needsChoice = false;
    else if (scoped.length === 1) { code.root = scoped[0].path; code.needsChoice = false; }
    else if (scoped.length > 1) { code.root = ""; code.needsChoice = true; }
    if (!code.root && paths.length > 1) code.needsChoice = true;
    code.confirmed = (candidates.code_roots || []).includes(code.root);
    const hasSource = [...composer.entries.keys()].some((path) => (code.root === "." || path === code.root || path.startsWith(`${code.root}/`)) && CODE_SUFFIXES.has(suffixOf(path)));
    code.error = code.root && !hasSource ? `The selected source directory has no scannable files: ${code.root}` : "";
  }
  const space = composer.slots.space;
  if (space) {
    const spaces = candidates.spaces || [];
    if (spaces.length) space.candidates = spaces.map((path) => ({ path, markers: [], reason: "Both taxonomies and contribution links are present" }));
    if (!spaces.includes(space.root) && spaces.length === 1) space.root = spaces[0];
    space.confirmed = spaces.includes(space.root);
    space.needsChoice = !space.root && spaces.length > 1;
    space.error = space.root && !space.confirmed ? `The scan did not confirm the selected landscape directory: ${space.root}` : "";
  }
}

async function ensureUploaded(composer, hooks) {
  if (!composer.dirty && composer.upload.package_path && composer.upload.inspection) return composer.upload;
  const entries = [...composer.entries.values()];
  // Paper extraction must not package leftover manual  idea  text, preventing stale input from entering the current run.
  if (!entries.length && ideaFilled(composer) && !noveltySeedFromPaper(composer.directions.novelty)) entries.push(ideaEntry(composer));
  if (!entries.length) throw new Error("Add materials for the selected dimensions or enter a research  idea.");
  const previousBusy = composer.busy;
  composer.busy = "upload";
  composer.upload = { ...composer.upload, phase: "building", error: "" };
  hooks.render();
  try {
    const built = await buildZip(entries);
    composer.upload = { ...composer.upload, phase: "uploading", count: built.count, size: built.blob.size };
    hooks.render();
    const filename = `${(composer.name || "materials").replace(/[\\/:*?"<>|]/g, "_").slice(0, 80) || "materials"}.zip`;
    const uploaded = await uploadPackage(new File([built.blob], filename, { type: "application/zip" }));
    composer.upload = { ...composer.upload, phase: "inspecting", package_path: uploaded.package_path };
    hooks.render();
    const inspection = await inspectPackage(uploaded.package_path);
    composer.upload = { phase: "ready", error: "", package_path: uploaded.package_path, inspection, count: built.count, size: built.blob.size };
    composer.dirty = false;
    reconcile(composer, inspection);
    return composer.upload;
  } catch (error) {
    composer.upload = { ...composer.upload, phase: "error", error: error.message };
    throw error;
  } finally {
    composer.busy = previousBusy;
    hooks.render();
  }
}

function slotBadge(composer, slot) {
  if (!slot) return "";
  if (slot.error) return '<span class="cmp-badge is-error">Read failed</span>';
  if (composer.busy === "upload") return '<span class="cmp-badge is-busy">Uploading</span>';
  if (slot.needsChoice) return '<span class="cmp-badge is-warn">Select an input</span>';
  const uploaded = !composer.dirty && composer.upload.phase === "ready" && slot.confirmed;
  if (uploaded) return '<span class="cmp-badge is-done">Uploaded</span>';
  return '<span class="cmp-badge is-picked">Selected </span>';
}

function chooser(key, slot, kind) {
  const options = kind === "root" ? (slot.candidates || []).map((item) => item.path) : (slot.choices || []);
  const current = kind === "root" ? slot.root : slot.path;
  if (options.length < 2 && !slot.needsChoice) return "";
  const attribute = kind === "root" ? "data-cmp-root" : "data-cmp-choose";
  return `<label class="cmp-chooser${slot.needsChoice ? " is-required" : ""}"><span>${kind === "root" ? "Confirm directory" : "Select candidate"}</span><select ${attribute}="${key}">
    ${current ? "" : '<option value="">Select one candidate</option>'}
    ${options.map((path) => `<option value="${esc(path)}" ${path === current ? "selected" : ""}>${esc(path === "." ? "Artifact package root" : path)}</option>`).join("")}
    ${current && !options.includes(current) ? `<option value="${esc(current)}" selected>${esc(current)}</option>` : ""}
  </select>${slot.needsChoice ? "<small>The package contains multiple candidates. Make an explicit selection before submitting.</small>" : ""}</label>`;
}

function materialPickers(composer, key, meta, busy, value) {
  if (!meta.folder) {
    return `<label class="cmp-pick${busy ? " is-busy" : ""}"><input type="file" data-cmp-pick="${key}" accept="${meta.accept}" ${busy ? "disabled" : ""}/><span>${busy ? "Reading…" : value ? "Replace file" : "Select file"}</span></label>`;
  }
  const zipLabel = busy ? "Reading…" : value ? "Replace ZIP" : "Select  ZIP";
  const dirLabel = value ? "Replace folder" : key === "space" ? "Select landscape folder" : "Select source folder";
  const zipPicker = `<label class="cmp-pick${busy ? " is-busy" : ""}"><input type="file" data-cmp-pick="${key}" accept="${meta.accept}" ${busy ? "disabled" : ""}/><span>${zipLabel}</span></label>`;
  if (!FOLDER_PICK_SUPPORTED) {
    return `${zipPicker}<span class="cmp-pick is-off" title="This browser does not support folder selection">${dirLabel}</span><small class="cmp-pick-note">This browser does not support folder selection. Use Select  ZIP.</small>`;
  }
  return `${zipPicker}<label class="cmp-pick${busy ? " is-busy" : ""}"><input type="file" data-cmp-pick-dir="${key}" webkitdirectory="" ${busy ? "disabled" : ""}/><span>${dirLabel}</span></label>`;
}

function materialRow(composer, key, directionId) {
  const meta = SLOT_META[key];
  const slot = composer.slots[key];
  const others = slotUsers(key, composer.directions).filter((id) => id !== directionId);
  const busy = composer.busy === key;
  const value = slot?.path || slot?.root || "";
  const sharedNote = meta.shared ? (others.length ? ` · Also used for  ${others.map((id) => DIRECTION_META[id].name).join(", ")}` : "") : "";
  return `<div class="cmp-mat${slot?.error ? " has-error" : ""}${value ? " has-value" : ""}" data-slot="${key}">
    <div class="cmp-mat-head">
      <span class="cmp-mat-label">${esc(meta.label)}${meta.shared ? '<em class="cmp-shared">Shared within task</em>' : ""}</span>
      ${slotBadge(composer, slot)}
    </div>
    <div class="cmp-mat-body">
      <div class="cmp-mat-value">${value ? `<b>${esc(slot.name)}</b><code>${esc(value)}</code>` : '<span class="cmp-mat-empty">Not selected</span>'}</div>
      <div class="cmp-mat-actions">
        ${materialPickers(composer, key, meta, busy, value)}
        ${slot ? `<button class="cmp-link" data-cmp-clear="${key}">Remove</button>` : ""}
      </div>
    </div>
    ${busy && meta.folder ? `<p class="cmp-mat-meta" data-cmp-progress="${key}">Reading ${esc(meta.label)} folder…</p>` : ""}
    <p class="cmp-mat-meta">${esc(slot?.detail || meta.hint)}${sharedNote}</p>
    ${slot ? chooser(key, slot, meta.archive ? "root" : "choose") : ""}
    ${slot?.error ? `<p class="cmp-mat-error">${esc(slot.error)}<button class="cmp-link" data-cmp-retry="${key}">Reselect</button></p>` : ""}
  </div>`;
}

function segmented(action, options, current, { disabled = {}, note = {} } = {}) {
  return `<div class="cmp-segmented">${options.map(([value, label, hint]) => `<button type="button" class="cmp-segment${current === value ? " is-active" : ""}" data-cmp-${action}="${value}" ${disabled[value] ? "disabled" : ""} title="${esc(note[value] || hint || "")}"><b>${esc(label)}</b><small>${esc(hint || "")}</small></button>`).join("")}</div>`;
}

function ideaFields(novelty) {
  return `<div class="cmp-fields">
    <label class="cmp-field"><span>Research title</span><input type="text" data-cmp-field="novelty.idea.title" value="${esc(novelty.idea.title)}" placeholder="Optional; identifies the report"/></label>
    <label class="cmp-field"><span>Research problem<i>Required</i></span><textarea rows="3" data-cmp-field="novelty.idea.problem_text" placeholder="What problem does the research address?">${esc(novelty.idea.problem_text)}</textarea></label>
    <label class="cmp-field"><span>Research proposal<i>Required</i></span><textarea rows="3" data-cmp-field="novelty.idea.solution_text" placeholder="Proposed solution and key components">${esc(novelty.idea.solution_text)}</textarea></label>
  </div>`;
}

function modelRoleGuide(id, role) {
  const guide = MODEL_ROLE_GUIDE[`${id}.${role}`];
  if (!guide) return "";
  return `<div class="cmp-model-guide"><b>Recommended model type</b>
    <div class="cmp-guide-row"><span class="cmp-guide-tier ${guide.cls}">Recommendation: ${esc(guide.type)}</span><small>${esc(guide.why)}</small></div>
    <small class="cmp-guide-note">Covered stages: ${esc(guide.stages)}.</small>
    <small class="cmp-guide-note">One model serves all stages covered by this role. Choose based on their combined requirements. Service defaults follow the backend configuration.</small></div>`;
}

function modelBlock(composer, id, role, label, hint) {
  const selection = selectionOf(composer, id, role) || selectionNew();
  const credentials = composer.models?.credentials || [];
  const listId = `cmp-models-${id}-${role}`;
  // Model catalog for the selected connection: preferred choices first, then manually added and discovered  ID；
  // A custom identifier can still be entered when the catalog is empty:  ID。
  const models = connectionModels(credentialOf(composer, selection) || {});
  const status = modelStatusOf(composer, id, role);
  const test = composer.modelTests[`${id}.${role}`];
  const canTest = Boolean(selection.credential_id && String(selection.model || "").trim() && composer.models?.management_enabled);
  const options = [
    `<option value="" ${!selection.credential_id ? "selected" : ""}>${SERVICE_DEFAULT}</option>`,
    ...credentials.map((item) => `<option value="${esc(item.id)}" ${item.id === selection.credential_id ? "selected" : ""} ${item.active ? "" : "disabled"}>${esc(item.name)}${item.active ? "" : "(Disabled)"}</option>`),
  ].join("");
  return `<div class="cmp-model" data-model="${id}.${role}">
    <div class="cmp-model-head">
      <b>${esc(label)}</b>
      <span class="cmp-model-state is-${status.tone}">${esc(status.text)}</span>
    </div>
    <div class="cmp-model-grid">
      <label class="cmp-field"><span>Connection</span><select data-cmp-cred="${id}.${role}">${options}</select></label>
      <label class="cmp-field"><span>Model</span><input type="text" maxlength="200" list="${listId}" data-cmp-model="${id}.${role}" value="${esc(selection.model)}" placeholder="${selection.credential_id ? "Select a model or enter a custom identifier ID" : "Leave empty to use the service default"}" autocomplete="off"/></label>
    </div>
    <datalist id="${listId}">${models.map((entry) => `<option value="${esc(entry.model)}">${esc(entry.source)}</option>`).join("")}</datalist>
    ${modelRoleGuide(id, role)}
    <div class="cmp-model-foot">
      <span class="cmp-model-hint">${esc(hint)}</span>
      <button type="button" class="cmp-link" data-cmp-modeltest="${id}.${role}" ${canTest ? "" : "disabled"} title="${composer.models?.management_enabled ? "Test the selected URL, key, and model combination" : "Connection tests require the local admin service"}">Test selected model</button>
    </div>
    ${selection.needs_confirm && selection.credential_id ? '<p class="cmp-model-warn">The connection changed. Confirm the model again; the previous connection model is not reused.</p>' : ""}
    ${test ? `<p class="cmp-model-test ${test.ok ? "is-ok" : "is-error"}">${esc(test.ok ? `Test passed: ${test.model}` : `Test failed: ${test.detail || ""}`)}</p>` : ""}
    ${!composer.models ? `<p class="cmp-model-warn">${esc(composer.modelsError || "Loading model connections.")}</p>` : ""}
  </div>`;
}

function saveDefaultRow(composer, id) {
  const checked = id === "novelty" ? composer.directions.novelty.save_default : composer.directions[id].llm.save_default;
  const label = id === "novelty" ? "Save as defaults for this dimension (reasoning and construction)" : "Save as defaults for this dimension";
  return `<label class="cmp-check cmp-model-default"><input type="checkbox" data-cmp-save-default="${id}" ${checked ? "checked" : ""}/><span>${label}</span></label>`;
}

function directionBody(composer, id) {
  const direction = composer.directions[id];
  if (id === "fidelity") {
    return `${modelBlock(composer, id, "llm", "Connection and model", "This connection and model cover paper reconstruction, code retrieval, claim verification, and fidelity scoring.")}
      ${saveDefaultRow(composer, id)}
      <div class="cmp-mode-note"><span class="cmp-chip is-fixed">Paper + Local source code</span><span class="cmp-chip is-off" title="This version uses a local source ZIP. Repository URL input is planned for a later version">Repository URL · Future version</span></div>
      ${materialRow(composer, "paper", id)}${materialRow(composer, "code", id)}`;
  }
  if (id === "effectiveness") {
    const available = executionAvailable(composer);
    const reason = composer.runtime?.execution?.reason || "Script execution is unavailable";
    return `${modelBlock(composer, id, "llm", "Connection and model", "Effectiveness uses an independent connection and model for extraction, planning, and coverage assessment in the selected mode.")}
      ${saveDefaultRow(composer, id)}
      ${segmented("effectiveness-mode", EFFECTIVENESS_MODES, direction.mode, { disabled: { execute: !available }, note: { execute: reason } })}
      ${direction.mode === "paper" ? materialRow(composer, "paper", id) : materialRow(composer, "proposal", id)}
      ${direction.mode === "execute" ? `${materialRow(composer, "code", id)}<label class="cmp-check"><input type="checkbox" data-cmp-field="effectiveness.execution_confirmed" ${direction.execution_confirmed ? "checked" : ""}/><span>I confirm using the selected proposal and code to run validation scripts in the task workspace</span></label>` : ""}
      ${direction.mode === "execute" && !available ? `<p class="cmp-blocked">${esc(reason)}</p>` : ""}
      ${direction.mode === "paper" ? '<p class="cmp-mat-meta">Coverage assessment does not mean the system executed the reported experiments.</p>' : ""}`;
  }
  const novelty = direction;
  const seedFromPaper = noveltySeedFromPaper(novelty);
  const needsManualIdea = noveltyManualIdeaRequired(novelty);
  const needsPaper = noveltyNeedsPaper(novelty);
  return `<div class="cmp-sub"><span class="cmp-sub-label">Assessment target</span>${segmented("novelty-input", [["paper", "Paper", "Use shared paper PDF"], ["idea", "Research  idea", "Enter problem and solution"]], novelty.input)}</div>
    <div class="cmp-sub"><span class="cmp-sub-label">Landscape source</span>${segmented("novelty-mode", [["reuse", "Reuse frozen landscape", "Upload frozen taxonomies and contribution links"], ["build", "Build Research Landscape", "Retrieve, screen, build, then assess"]], novelty.mode)}</div>
    ${novelty.mode === "build" ? `<div class="cmp-sub"><span class="cmp-sub-label">idea Source</span>${segmented("novelty-idea-source", [["paper", "Extract from paper idea", "Parse the shared paper and extract its research problem and solution"], ["manual", "User input idea", "Enter the research problem and solution manually"]], novelty.idea_source || "paper")}</div>
      ${seedFromPaper ? '<p class="cmp-mat-meta">The seed input comes from the shared paper below PDF: The run first generates two separate outputs: ——the main paper contribution (used only to assess the paper after construction) and a domain-level description (used for retrieval, ScopeCard, and screening).If domain-description generation fails, construction stops rather than falling back to the main contribution. The target paper is excluded from reference candidates by paper identity.</p>' : ""}` : ""}
    ${modelBlock(composer, id, "reasoning", "Reasoning model", "Paper extraction (if applicable), Semantic matching and contribution-link verification use the selected reasoning model, as do taxonomy design and auditing when building a landscape.")}
    ${novelty.mode === "build"
      ? modelBlock(composer, id, "construction", "Construction model", "Scope definition, retrieval planning, paper extraction, screening, and classification use the selected construction model.")
      : '<p class="cmp-model-note">Reusing a landscape requires only the reasoning configuration, not construction settings.</p>'}
    ${saveDefaultRow(composer, id)}
    ${needsPaper ? `${materialRow(composer, "paper", id)}${novelty.input !== "paper" && seedFromPaper ? '<p class="cmp-mat-meta">This paper is only the source for extracting the seed  idea ; the assessment target is determined by the selection above.</p>' : ""}` : ""}
    ${novelty.mode === "reuse" ? `${materialRow(composer, "space", id)}<p class="cmp-mat-meta">Task creation uses the uploaded frozen landscape. A landscape built in this task can later be reused from its workspace.</p>` : ""}
    ${needsManualIdea ? ideaFields(novelty) : ""}
    ${novelty.mode === "build" ? `<div class="cmp-fields"><label class="cmp-field"><span>Research area (optional)</span><input type="text" data-cmp-field="novelty.domain" value="${esc(novelty.domain)}" placeholder="If empty, infer the area from  idea ; otherwise use the specified area"/></label>
      <div class="cmp-numbers">${[["min_papers", "Minimum papers"], ["max_papers", "Suggested maximum (scope review)"], ["max_candidates", "Review limit per round"]].map(([key, label]) => `<label class="cmp-field"><span>${label}</span><input type="number" min="1" data-cmp-field="novelty.${key}" value="${esc(novelty[key])}"/></label>`).join("")}</div><p class="cmp-mat-meta">Both  idea  sources support automatic area inference; an explicit area takes precedence.“The review limit per round is a cost budget, not a candidate-pool cutoff. Remaining candidates stay pending for continued screening.“The suggested maximum triggers scope review; it does not discard papers already found eligible.</p></div>` : ""}`;
}

function directionCard(composer, id) {
  const meta = DIRECTION_META[id];
  const direction = composer.directions[id];
  const status = directionStatus(composer, id);
  const problems = [...status.errors, ...status.environment, ...status.model];
  const state = !direction.enabled ? "Not selected" : problems.length ? `Missing  ${problems.length}  items` : "Materials ready";
  return `<article class="cmp-dir${direction.enabled ? " is-on" : ""}${composer.entering === id ? " is-entering" : ""}" data-direction="${id}">
    <label class="cmp-dir-head">
      <input type="checkbox" data-cmp-toggle="${id}" ${direction.enabled ? "checked" : ""}/>
      <span class="cmp-dir-index">${meta.index}</span>
      <span class="cmp-dir-title"><b>${esc(meta.name)}</b><small>${esc(meta.hint)}</small></span>
      <span class="cmp-dir-state${direction.enabled && !problems.length ? " is-ready" : ""}">${esc(state)}</span>
    </label>
    ${direction.enabled ? `<div class="cmp-dir-body">${directionBody(composer, id)}
      ${problems.length ? `<ul class="cmp-missing">${problems.map((text) => `<li>${esc(text)}</li>`).join("")}</ul>` : '<p class="cmp-ready-note">Materials for this dimension are complete; it can start independently.</p>'}</div>` : ""}
  </article>`;
}

function modelRail(composer) {
  const selected = DIRECTION_ORDER.filter((id) => composer.directions[id].enabled);
  const rows = selected.flatMap((id) => modelRoles(composer, id).map((role) => {
    const status = modelStatusOf(composer, id, role);
    const name = role === "reasoning" ? "Reasoning" : role === "construction" ? "Construction" : "Model";
    return `<li><b>${esc(DIRECTION_META[id].name)} · ${name}</b><span class="is-${status.tone}">${esc(status.text)}</span></li>`;
  })).join("");
  return `<article class="cmp-card cmp-model-rail">
    <div class="cmp-card-head"><h2>Selected models</h2><button class="cmp-link" data-page="models">Model connections</button></div>
    ${rows ? `<ul class="cmp-rail-models">${rows}</ul>` : '<p class="cmp-card-note">Select dimensions to see their connections and models. Unselected connections use service defaults.</p>'}
    ${composer.models ? "" : `<p class="cmp-card-note is-warn">${esc(composer.modelsError || "Loading model connections.")}</p>`}
    <p class="cmp-card-note">The task stores connection references and model IDs. At startup, the backend resolves the corresponding URLs and keys. Each dimension card recommends a model type for its roles.</p>
  </article>`;
}

function railSlotLine(composer, key) {
  const slot = composer.slots[key];
  const users = slotUsers(key, composer.directions);
  const value = slot?.path || slot?.root || "";
  return `<li class="cmp-rail-slot${slot ? " has-value" : ""}${users.length ? " is-used" : ""}">
    <span class="cmp-rail-dot"></span>
    <div><b>${esc(SLOT_META[key].label)}</b>${value ? `<code>${esc(value)}</code>` : "<small>Not selected</small>"}</div>
    <span class="cmp-rail-use">${users.length ? users.map((id) => DIRECTION_META[id].name).join("·") : "Not used"}</span>
  </li>`;
}

// Literature-service summary for new landscape construction: retrieval sources, years, credential status, and checks.，
// Provide a configuration entry point. Hide this card in reuse mode, which does not retrieve literature.）。
function literatureRailCard(composer) {
  const novelty = composer.directions.novelty;
  if (!novelty.enabled || novelty.mode !== "build") return "";
  const lit = modelState.data?.literature;
  if (!lit) return "";
  const labels = { openalex: "OpenAlex", semantic_scholar: "Semantic Scholar", arxiv: "arXiv", ieee: "IEEE" };
  const chip = (state) => `<span class="ms-chip ${state.key_set ? "is-key" : "is-warn"}">${esc(state.key_set ? "Configured" : "Anonymous access")}</span>`;
  const keyRows = Object.entries(lit.credentials || {}).map(([name, state]) =>
    `<li><b>${esc(labels[name] || name)}</b>${chip(state)}<small>${esc(state.source_label || "")}</small></li>`).join("");
  const check = lit.check;
  const checkChip = lit.errors?.length
    ? '<span class="ms-chip is-warn">Configuration incomplete</span>'
    : !check ? '<span class="ms-chip is-key">Configuration complete · Connectivity not checked</span>'
      : check.config_changed ? '<span class="ms-chip is-warn">Check expired</span>'
        : check.results.every((item) => item.status === "available") ? '<span class="ms-chip is-ok">Check passed</span>'
          : check.results.some((item) => item.status === "available") ? '<span class="ms-chip is-warn">Check partially passed</span>'
            : '<span class="ms-chip is-error">Check failed</span>';
  return `<article class="cmp-card cmp-lit-rail">
    <div class="cmp-card-head"><h2>Literature services</h2><button class="cmp-link" data-page="models">Configure</button></div>
    <p class="cmp-card-note">New landscape construction will use retrieval settings saved in Model connections → Literature services. Settings are frozen at startup before a connectivity preflight. Configured  ≠ Check passed ≠  construction complete.</p>
    <dl class="cmp-facts">
      <div><dt>Retrieval sources</dt><dd>${esc((lit.database_labels || []).join(", ") || "Not selected")}</dd></div>
      <div><dt>Year range</dt><dd>${esc(lit.start_year ?? "?")} – ${esc(lit.end_year ?? "?")}</dd></div>
      <div><dt>Unpaywall</dt><dd>${lit.unpaywall_enabled ? "Email configured (open-access lookup)" : "Not configured (no open-access lookup)"}</dd></div>
      <div><dt>Connectivity check</dt><dd>${checkChip}</dd></div>
    </dl>
    <ul class="cmp-rail-models cmp-lit-keys">${keyRows}</ul>
    ${(lit.errors || []).length ? `<ul class="cmp-missing">${lit.errors.map((text) => `<li>${esc(text)}</li>`).join("")}</ul>` : ""}
    ${check?.partial ? `<p class="cmp-card-note is-warn">${esc(check.warning || "Only some retrieval sources are accessible; literature coverage may be limited.")}</p>` : ""}
    <p class="cmp-card-note">Credentials are separate from  LLM  credentials. Anonymous requests may be rate limited; API availability does not guarantee full-text access.</p>
  </article>`;
}

function uploadPanel(composer) {
  const upload = composer.upload;
  const phaseText = { idle: "Not uploaded", building: "Packaging materials", uploading: "Uploading artifact package", inspecting: "Server scan in progress", ready: "Received and scanned by server", stale: "Materials changed; upload again", error: "Upload or scan failed" }[upload.phase] || upload.phase;
  return `<article class="cmp-card cmp-upload" data-phase="${esc(upload.phase)}">
    <div class="cmp-card-head"><h2>Submission package status</h2><span class="cmp-phase">${esc(phaseText)}</span></div>
    <p class="cmp-card-note">The frontend packages individually selected materials into a ZIP archive. The shared paper is included once; materials are marked uploaded only after the server scan succeeds.</p>
    ${upload.package_path ? `<dl class="cmp-facts"><div><dt>Package identifier</dt><dd><code>${esc(upload.package_path)}</code></dd></div><div><dt>Entries</dt><dd>${upload.count}  items · ${formatBytes(upload.size)}</dd></div></dl>` : ""}
    ${ideaOnly(composer) ? '<p class="cmp-card-note">No files selected. The entered research problem, solution, and area will be written to  <code>idea/research_idea.md</code>  and packaged together.</p>' : ""}
    ${composer.importInfo ? `<p class="cmp-card-note">Import source: <code>${esc(composer.importInfo.filename)}</code></p>` : ""}
    ${upload.error ? `<p class="cmp-mat-error">${esc(upload.error)}</p>` : ""}
    <button class="cmp-button is-quiet" data-cmp-action="upload" ${composer.busy ? "disabled" : ""}>${upload.phase === "error" ? "Retry upload and scan" : "Upload and scan materials"}</button>
  </article>`;
}

function readinessPanel(composer) {
  const selected = DIRECTION_ORDER.filter((id) => composer.directions[id].enabled);
  const lines = selected.map((id) => {
    const status = directionStatus(composer, id);
    const problems = [...status.errors, ...status.environment, ...status.model];
    return `<li class="${problems.length ? "is-blocked" : "is-ready"}"><b>${esc(DIRECTION_META[id].name)}</b><span>${problems.length ? esc(problems.join("; ")) : "Materials and models ready"}</span></li>`;
  });
  const defaultWarnings = serviceDefaultWarnings(composer);
  const unknownConfig = !composer.runtime;
  return `<article class="cmp-card">
    <div class="cmp-card-head"><h2>Checks by dimension</h2><button class="cmp-link" data-cmp-action="refresh-runtime">Recheck configuration</button></div>
    ${lines.length ? `<ul class="cmp-readiness">${lines.join("")}</ul>` : '<p class="cmp-card-note">Select dimensions to see missing requirements. Incomplete dimensions do not prevent other dimensions from being saved or started.</p>'}
    ${defaultWarnings.length ? `<p class="cmp-card-note is-warn">${defaultWarnings.map((id) => esc(DIRECTION_META[id].name)).join(", ")}: a task can be saved with missing service-default environment settings, but the backend will reject those dimensions at startup.</p>` : ""}
    ${unknownConfig ? '<p class="cmp-card-note is-warn">Configuration status is unknown. Recheck it.</p>' : ""}
    <p class="cmp-card-note">Submission requires at least one selected dimension to be ready.</p>
</article>`;
}

function confirmPanel(composer) {
  if (!composer.confirm) return "";
  const { key, fileName, affected, currentName, sameName } = composer.confirm;
  return `<div class="cmp-scrim" role="dialog" aria-modal="true" aria-label="Replace shared materials"><div class="cmp-confirm">
    <span class="eyebrow">Shared materials changed</span>
    <h2>Replace${esc(SLOT_META[key].label)}?</h2>
    ${sameName ? '<p class="cmp-confirm-warn">The filename is unchanged but the content differs; this is treated as a replacement.</p>' : ""}
    <p><code>${esc(currentName)}</code>  will be replaced by  <code>${esc(fileName)}</code>.The task maintains one shared copy. These selected dimensions will use the new file: : </p>
    <ul>${affected.map((id) => `<li>${esc(DIRECTION_META[id].full)}</li>`).join("")}</ul>
    <p class="cmp-confirm-hint">Cancelling keeps the existing version for all selected dimensions.</p>
    <div class="cmp-confirm-actions"><button class="cmp-button is-quiet" data-cmp-action="cancel-replace">Cancel</button><button class="cmp-button" data-cmp-action="confirm-replace">Confirm replacement</button></div>
  </div></div>`;
}

function flowStrip(composer) {
  const selected = DIRECTION_ORDER.filter((id) => composer.directions[id].enabled);
  const novelty = composer.directions.novelty;
  //  and  materialErrors / Use the same path rules as the backend: only a manual  idea  source makes the entered text a required material.
  const needsManualIdea = novelty.enabled && noveltyManualIdeaRequired(novelty);
  const ideaDone = Boolean(novelty.idea?.problem_text?.trim() && novelty.idea?.solution_text?.trim());
  const need = [...requiredSlots(composer.directions), ...(needsManualIdea ? ["idea"] : [])];
  const filled = need.filter((key) => {
    if (key === "idea") return ideaDone;
    const slot = composer.slots[key];
    return slot && (slot.path || slot.root) && !slot.error && !slot.needsChoice;
  });
  const materialsDone = Boolean(need.length) && filled.length === need.length;
  const phase = composer.upload.phase;
  const phaseText = { idle: "Not uploaded", building: "Packaging", uploading: "Uploading", inspecting: "Server scan", ready: "Scanned by server", stale: "Materials changed", error: "Upload failed" }[phase] || phase;
  const steps = [
    { n: "01", label: "Choose dimensions", value: selected.length ? `${selected.length} / 3  dimensions` : "None selected", state: selected.length ? "done" : "active",
      extra: `<span class="cmp-flow-dots">${DIRECTION_ORDER.map((id) => `<i class="${composer.directions[id].enabled ? `on dir-${id}` : ""}" title="${esc(DIRECTION_META[id].name)}"></i>`).join("")}</span>` },
    { n: "02", label: "Individual materials", value: need.length ? `${filled.length} / ${need.length}  ready` : "Select dimensions to expand", state: !selected.length ? "todo" : materialsDone ? "done" : "active", extra: "" },
    { n: "03", label: "Package and submit", value: phaseText, state: phase === "ready" ? "done" : materialsDone ? "active" : "todo", extra: "" },
  ];
  return `<ol class="cmp-flow" aria-label="Task creation progress">${steps.map((step) => `<li class="is-${step.state}">
    <span class="cmp-flow-node"><i></i><b>${step.n}</b></span>
    <span class="cmp-flow-copy"><small>${step.label}</small><strong>${esc(step.value)}</strong>${step.extra}</span>
  </li>`).join("")}</ol>`;
}

export function composerPage(composer) {
  const blockers = composerBlockers(composer);
  const selected = DIRECTION_ORDER.filter((id) => composer.directions[id].enabled);
  const anyReady = selected.some((id) => directionStatus(composer, id).ready);
  const busy = Boolean(composer.busy);
  const canSave = !blockers.length && !busy;
  const canLaunch = canSave && anyReady;
  const html = `<main class="composer-page"><section class="composer-shell">
    <header class="composer-head">
      <span class="eyebrow">Create assessment · DIRECTION FIRST</span>
      <h1>Choose dimensions, <em>then add materials.</em></h1>
      <p>Select the dimensions to assess and add their files. A shared paper is uploaded once. Deselecting a dimension or switching modes preserves selected files.</p>
      <div class="composer-head-actions">
        <label class="cmp-import"><input type="file" data-cmp-pick="__import" accept=".zip" ${busy ? "disabled" : ""}/><span>Import existing artifact package</span></label>
        <span class="cmp-head-note">Alternative entry: import a package and use the server scan to assign detected materials to dimensions.</span>
      </div>
      ${flowStrip(composer)}
      ${composer.notice ? `<p class="cmp-notice">${esc(composer.notice)}</p>` : ""}
    </header>
    <div class="composer-grid">
      <div class="composer-directions">${DIRECTION_ORDER.map((id) => directionCard(composer, id)).join("")}</div>
      <aside class="composer-rail">
        <article class="cmp-card">
          <div class="cmp-card-head"><h2>Task materials</h2><span class="cmp-phase">${composer.entries.size}  files${ideaOnly(composer) ? " + idea Text" : ""}</span></div>
          <ul class="cmp-rail-slots">${Object.keys(SLOT_META).map((key) => railSlotLine(composer, key)).join("")}</ul>
        </article>
        ${modelRail(composer)}
        ${literatureRailCard(composer)}
        ${uploadPanel(composer)}
        ${readinessPanel(composer)}
        <article class="cmp-card cmp-submit">
          <label class="cmp-field"><span>Task name</span><input type="text" data-cmp-name maxlength="120" value="${esc(composer.name)}" placeholder="Leave empty to use the default name"/></label>
          ${blockers.length ? `<ul class="cmp-missing">${blockers.map((text) => `<li>${esc(text)}</li>`).join("")}</ul>` : ""}
          <div class="cmp-submit-actions">
            <button class="cmp-button is-quiet" data-cmp-action="save" ${canSave ? "" : "disabled"}>${composer.busy === "save" ? "Saving…" : "Save task; start modules separately"}</button>
            <button class="cmp-button" data-cmp-action="launch" ${canLaunch ? "" : "disabled"}>${composer.busy === "launch" ? "Starting…" : "Start ready dimensions"}</button>
          </div>
          <p class="cmp-card-note">Tasks can be saved with missing materials; incomplete dimensions are marked separately. Modules run serially: fidelity → effectiveness → novelty. The next module starts when its predecessor finishes.</p>
        </article>
      </aside>
    </div>
  </section>${confirmPanel(composer)}</main>`;
  composer.entering = "";
  return html;
}

function setField(composer, path, value) {
  const keys = path.split(".");
  let target = composer.directions;
  for (const key of keys.slice(0, -1)) target = target[key] ||= {};
  target[keys.at(-1)] = value;
  // Text-only  idea  submissions are generated from text. Repackage after text changes to keep the packaged  idea  consistent with the configuration.
  if (!composer.entries.size && composer.upload.phase === "ready" && (path === "novelty.domain" || path.startsWith("novelty.idea."))) {
    composer.dirty = true;
    composer.upload = { ...composer.upload, phase: "stale" };
  }
}

export function initComposer(hooks) {
  const get = () => hooks.composer();
  const withComposer = (fn) => (event) => {
    const composer = get();
    if (composer) fn(composer, event);
  };

  document.addEventListener("change", withComposer(async (composer, event) => {
    const element = event.target;
    if (element.dataset.cmpToggle) {
      composer.directions[element.dataset.cmpToggle].enabled = element.checked;
      composer.entering = element.checked ? element.dataset.cmpToggle : "";
      composer.notice = "";
      composer.configured = true;
      hooks.render();
      return;
    }
    if (element.dataset.cmpPick) {
      const file = element.files?.[0];
      element.value = "";
      if (!file) return;
      const key = element.dataset.cmpPick;
      if (key === "__import") { await importPackage(composer, file, hooks); return; }
      const pending = await sharedReplace(composer, key, file, hooks);
      if (pending) {
        composer.confirm = pending;
        hooks.render();
        return;
      }
      await applyFile(composer, key, file, hooks);
      return;
    }
    if (element.dataset.cmpPickDir) {
      const files = [...(element.files || [])];
      element.value = "";
      // When selection is cancelled,  files  is empty; retain existing materials without changes.
      if (!files.length) return;
      if (composer.busy) return;
      const key = element.dataset.cmpPickDir;
      if (!SLOT_META[key]?.folder) return;
      await applyMaterialFolder(composer, key, files, hooks);
      return;
    }
    if (element.dataset.cmpRoot) {
      const slot = composer.slots[element.dataset.cmpRoot];
      if (!slot) return;
      slot.root = element.value;
      slot.needsChoice = !element.value;
      slot.confirmed = (composer.upload.inspection?.input_candidates?.code_roots || []).includes(element.value)
        || (composer.upload.inspection?.input_candidates?.spaces || []).includes(element.value);
      slot.error = "";
      hooks.render();
      return;
    }
    if (element.dataset.cmpChoose) {
      const slot = composer.slots[element.dataset.cmpChoose];
      if (!slot) return;
      slot.path = element.value;
      slot.name = baseName(element.value);
      slot.paths = element.value ? [element.value] : [];
      slot.needsChoice = !element.value;
      slot.error = "";
      hooks.render();
      return;
    }
    if (element.dataset.cmpCred) {
      const [id, role] = element.dataset.cmpCred.split(".");
      const target = id === "novelty" ? composer.directions.novelty[role] : composer.directions[id].llm;
      if (element.value !== target.credential_id) {
        target.credential_id = element.value;
        // A model name belongs to one service: switching credentials must not
        // silently carry the previous provider's model over.
        target.model = "";
        target.needs_confirm = Boolean(element.value);
        delete composer.modelTests[`${id}.${role}`];
      }
      hooks.render();
      return;
    }
    if (element.dataset.cmpModel) {
      const [id, role] = element.dataset.cmpModel.split(".");
      const target = id === "novelty" ? composer.directions.novelty[role] : composer.directions[id].llm;
      target.model = element.value;
      target.needs_confirm = false;
      delete composer.modelTests[`${id}.${role}`];
      hooks.render();
      return;
    }
    if (element.dataset.cmpSaveDefault) {
      const id = element.dataset.cmpSaveDefault;
      if (id === "novelty") composer.directions.novelty.save_default = element.checked;
      else composer.directions[id].llm.save_default = element.checked;
      hooks.render();
      return;
    }
    if (element.dataset.cmpField) {
      const path = element.dataset.cmpField;
      setField(composer, path, element.type === "checkbox" ? element.checked : element.type === "number" ? Number(element.value) : element.value);
      hooks.render();
    }
  }));

  document.addEventListener("input", withComposer((composer, event) => {
    const element = event.target;
    if (element.hasAttribute("data-cmp-name")) { composer.name = element.value; return; }
    if (element.dataset.cmpModel) {
      const [id, role] = element.dataset.cmpModel.split(".");
      const target = id === "novelty" ? composer.directions.novelty[role] : composer.directions[id].llm;
      target.model = element.value;
      target.needs_confirm = false;
      return;
    }
    if (element.dataset.cmpField && element.type !== "checkbox" && element.type !== "number") {
      setField(composer, element.dataset.cmpField, element.value);
      if (!event.isComposing) hooks.render();
    }
  }));

  document.addEventListener("compositionend", withComposer((composer, event) => {
    const element = event.target;
    if (element.dataset.cmpField && element.type !== "checkbox" && element.type !== "number") {
      setField(composer, element.dataset.cmpField, element.value);
      hooks.render();
    }
  }));

  document.addEventListener("click", withComposer(async (composer, event) => {
    const button = event.target.closest("button");
    if (!button) return;
    const mode = button.dataset.cmpEffectivenessMode;
    if (mode) { composer.directions.effectiveness.mode = mode; composer.configured = true; hooks.render(); return; }
    if (button.dataset.cmpNoveltyInput) { composer.directions.novelty.input = button.dataset.cmpNoveltyInput; composer.configured = true; hooks.render(); return; }
    if (button.dataset.cmpNoveltyIdeaSource) { composer.directions.novelty.idea_source = button.dataset.cmpNoveltyIdeaSource; composer.configured = true; hooks.render(); return; }
    if (button.dataset.cmpNoveltyMode) { composer.directions.novelty.mode = button.dataset.cmpNoveltyMode; composer.configured = true; hooks.render(); return; }
    if (button.dataset.cmpModeltest) {
      const [id, role] = button.dataset.cmpModeltest.split(".");
      const selection = id === "novelty" ? composer.directions.novelty[role] : composer.directions[id].llm;
      const model = String(selection.model || "").trim();
      if (!selection.credential_id) { hooks.toast("Select a connection before testing a model."); return; }
      if (!model) { hooks.toast("Enter a model name before testing the connection."); return; }
      composer.modelTests[`${id}.${role}`] = { model, pending: true };
      hooks.render();
      try {
        const result = await testModelCredential(selection.credential_id, model);
        composer.modelTests[`${id}.${role}`] = { model, ok: Boolean(result.ok), detail: `${result.detail || ""}${result.status ? `(HTTP ${result.status})` : ""}` };
      } catch (error) {
        composer.modelTests[`${id}.${role}`] = { model, ok: false, detail: error.message };
      }
      hooks.render();
      return;
    }
    if (button.dataset.cmpClear) { clearSlot(composer, button.dataset.cmpClear); hooks.render(); return; }
    if (button.dataset.cmpRetry) {
      const input = document.querySelector(`[data-cmp-pick="${button.dataset.cmpRetry}"]`);
      input?.click();
      return;
    }
    const action = button.dataset.cmpAction;
    if (!action) return;
    if (action === "cancel-replace") { composer.confirm = null; hooks.render(); return; }
    if (action === "confirm-replace") {
      const pending = composer.confirm;
      composer.confirm = null;
      hooks.render();
      if (pending) await applyFile(composer, pending.key, pending.file, hooks);
      return;
    }
    if (action === "refresh-runtime") {
      composer.runtime = await getRuntimeReadiness().catch(() => null);
      hooks.render();
      hooks.toast(composer.runtime ? "Configuration status refreshed; connectivity was not tested." : "Configuration status is unknown. Try again.");
      return;
    }
    if (action === "upload") {
      try { await ensureUploaded(composer, hooks); hooks.toast("Artifact package uploaded and scanned."); } catch (error) { hooks.toast(`Upload failed: ${error.message}`); }
      return;
    }
    if (action === "save" || action === "launch") {
      const blockers = composerBlockers(composer);
      if (blockers.length) { hooks.toast(blockers[0]); return; }
      composer.busy = action;
      hooks.render();
      try {
        await ensureUploaded(composer, hooks);
        const remaining = composerBlockers(composer);
        if (remaining.length) throw new Error(remaining[0]);
        const task = await createEvaluation(composer.upload.package_path, { modules: composerConfig(composer) }, composer.name.trim(), composerInputs(composer));
        const defaultsNote = await persistDefaults(composer);
        if (action === "save") { hooks.onSaved(task); if (defaultsNote) hooks.toast(defaultsNote); return; }
        const result = await startSavedEvaluation(task.id);
        hooks.onLaunched(task, result);
        if (defaultsNote) hooks.toast(defaultsNote);
      } catch (error) {
        hooks.toast(`${action === "save" ? "Save" : "Start"} failed: ${error.message}`);
      } finally {
        composer.busy = "";
        hooks.render();
      }
    }
  }));
}
