// Multi-module views use the existing workbench cards, rail and typography.
export const labels = { fidelity: 'Code Fidelity Assessment', effectiveness: 'Idea Effectiveness Assessment', novelty: 'Idea Novelty Assessment' };
export const statusLabel = value => ({draft:'Not started',blocked:'Waiting for inputs or configuration',skipped:'Not run',queued:'Waiting to run',running:'In progress',partial:'Partial results available',completed:'Completed',completed_with_issues:'Workflow finished; review needed',planned:'Plan generated',failed:'Run failed',interrupted:'Run interrupted',screening_incomplete:'Round complete; further screening pending',screening_insufficient:'Insufficient reference literature',screening_scope_review_required:'Waiting for scope review',taxonomy_review_required:'Taxonomy review needed',taxonomy_paused:'Taxonomy construction paused'}[value] || value || 'Not run');
const esc = value => String(value ?? '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;').replaceAll("'",'&#39;');
const pretty = data => `<pre>${esc(JSON.stringify(data ?? null,null,2))}</pre>`;
const detail = (name,value) => `<details><summary>${esc(name)}</summary>${pretty(value)}</details>`;
export const defaults = () => ({fidelity:{enabled:true,mode:'presence'},effectiveness:{enabled:true,mode:'paper'},novelty:{enabled:false,mode:'reuse',input:'paper',idea_source:'paper',space_path:'',reuse_run_id:'',idea:{title:'',problem_text:'',solution_text:''},domain:'',min_papers:10,max_papers:30,max_candidates:120}});
// Determine the idea source for new landscape construction; task creation and the workspace share these rules.
// Older configurations without idea_source use manual input.
export const noveltySeedFromPaper = v => v.mode === 'build' && (v.idea_source || 'manual') === 'paper';
export const noveltyManualIdeaRequired = v => (v.mode === 'build' && (v.idea_source || 'manual') === 'manual') || (v.input === 'idea' && !noveltySeedFromPaper(v));
export const noveltyNeedsPaper = v => v.input === 'paper' || noveltySeedFromPaper(v);
function field(path,label,value,type='text') { return `<label class="multi-field"><b>${label}</b>${type==='textarea' ? `<textarea data-module-field="${path}">${esc(value)}</textarea>` : `<input type="${type}" data-module-field="${path}" value="${esc(value)}"/>`}</label>`; }
function select(path,label,options,value,disabled=[]) { return `<label class="multi-field"><b>${label}</b><select data-module-field="${path}">${options.map(([id,text]) => `<option value="${esc(id)}" ${value===id?'selected':''} ${disabled.includes(id)?'disabled':''}>${esc(text)}</option>`).join('')}</select></label>`; }
export function configFields(cfg, candidates={}, previous=[]) {
  cfg=cfg || defaults(); const e=cfg.effectiveness,n=cfg.novelty;
  const builds=previous.filter(r=>r.module==='novelty'&&r.build_status==='completed');
  const spaces=candidates.spaces||[];

  const spaceSources=`${spaces.length?select('novelty.space_path','Frozen landscape in the uploaded package',[['','Select a landscape'],...spaces.map(p=>[p,p])],n.space_path):''}${builds.length?select('novelty.reuse_run_id','or reuse one built in this task',[['','Do not reuse a historical run'],...builds.map(r=>[r.id,`${r.id} · ${statusLabel(r.status)}`])],n.reuse_run_id||''):''}${!spaces.length&&!builds.length?'<p class="run-error">No frozen landscape is available in this task. Upload materials or build a new landscape.</p>':'<p>Select one source. The system validates the landscape and archives a frozen copy and its hashes with the run.</p>'}`;
  return `<section class="multi-options">${Object.entries(labels).map(([id,label]) => `<label><input type="checkbox" data-module-enabled="${id}" ${cfg[id]?.enabled?'checked':''}/> ${label}</label>`).join('')}</section>
  ${e.enabled?`<article class="content-card">${select('effectiveness.mode','Effectiveness mode',[['paper','Assess the coverage of reported experiments'],['plan','Generate an evaluation plan from a proposal']],e.mode)}${e.mode==='plan'?`<label class="cmp-check preview-option"><input type="checkbox" data-module-field="effectiveness.offline" ${e.offline===true?'checked':''}/><span><b>Offline preview</b><small>Generate a deterministic sample plan from the bundled vectors. This dimension makes no model API calls in preview mode.</small></span></label>`:''}<p>Neither mode executes experiments.</p></article>`:''}
  ${n.enabled?`<article class="content-card">${select('novelty.mode','Novelty mode',[['reuse','Use an existing frozen landscape'],['build','Build a landscape: retrieve, screen, construct, then assess']],n.mode)}${select('novelty.input','Assessment input',[['paper','Confirmed paper PDF'],['idea','Confirmed research idea']],n.input)}${n.mode==='build'?select('novelty.idea_source','Source of the research idea',[['paper','Extract the problem and solution from the shared paper'],['manual','Enter the problem and solution manually']],n.idea_source||'manual'):''}${n.mode==='reuse'?spaceSources:''}
  ${n.mode==='build'&&noveltySeedFromPaper(n)?`<p>The paper provides the main contribution for assessment and a separate research area for literature retrieval and screening. Landscape construction stops if the research area cannot be extracted.</p>`:''}
  ${noveltyManualIdeaRequired(n)?`${field('novelty.idea.title','Research title',n.idea?.title)}${field('novelty.idea.problem_text','Research idea: Problem',n.idea?.problem_text,'textarea')}${field('novelty.idea.solution_text','Research idea: Solution',n.idea?.solution_text,'textarea')}`:''}
  ${n.mode==='build'?`${field('novelty.domain','Research area (optional; inferred if empty)',n.domain)}<div class="result-columns">${field('novelty.min_papers','Minimum reference papers',n.min_papers,'number')}${field('novelty.max_papers','Suggested maximum (scope review)',n.max_papers,'number')}${field('novelty.max_candidates','Review limit per round',n.max_candidates,'number')}</div><p>The review limit is a per-round cost budget: remaining candidates stay pending rather than being discarded by database order. The suggested maximum triggers scope review without truncating eligible papers. Construction and reasoning models are called separately, and construction/assessment states are retained independently.</p>`:''}</article>`:''}`;
}
export function inputFields(inputs,candidates={}) {
  return [['paper','Paper PDF',candidates.documents||[]],['proposal','Research proposal',candidates.proposals||[]],['code_root','Source directory',candidates.code_roots||[]]].map(([key,label,paths])=>{
    const current=inputs[key]||'';
    const options=current&&!paths.includes(current)?[current,...paths]:paths;
    return `<label class="multi-field"><b>${label}</b><select data-input-override="${key}"><option value="" ${current?'':'selected'}>Not selected yet</option>${options.map(p=>`<option value="${esc(p)}" ${current===p?'selected':''}>${esc(p==='.'?'Artifact package root':p)}</option>`).join('')}</select><small>${current?`Currently saved: <code>${esc(current)}</code>`:'Not selected'}</small></label>`;
  }).join('');
}
export function materialErrors(cfg,inputs) {
  return Object.entries(cfg).filter(([,v])=>v.enabled).map(([m,v])=>{
    const missing=[]; const need=(key,label)=>{if(!inputs[key])missing.push('Missing '+label);};
    if(m==='fidelity'){need('paper','Paper');need('code_root','Code');}
    if(m==='effectiveness'){if(v.mode==='paper')need('paper','Paper');else need('proposal','Research proposal');}
    if(m==='novelty'){if(noveltyNeedsPaper(v))need('paper','Paper');if(v.mode==='reuse'&&!v.space_path&&!v.reuse_run_id)missing.push('Frozen landscape missing');if(v.mode==='reuse'&&v.space_path&&v.reuse_run_id)missing.push('Select only one landscape source');if(noveltyManualIdeaRequired(v)&&(!v.idea?.problem_text?.trim()||!v.idea?.solution_text?.trim()))missing.push('Missing research idea problem and solution');}
    return {module:m,errors:missing};
  });
}
const LIT_LABELS={openalex:'OpenAlex',semantic_scholar:'Semantic Scholar',arxiv:'arXiv',ieee:'IEEE'};
const LIT_PREFLIGHT_LABELS={available:'Accessible',authentication_failed:'Authentication failed',rate_limited:'Rate limited',timeout:'Timeout',network_error:'Network failure',invalid_response:'Invalid response',http_error:'API error',missing_key:'Missing key'};
const ERROR_CATEGORY_LABELS={retrieval_unavailable:'Retrieval service unavailable',retrieval_auth_failed:'Retrieval authentication failed',retrieval_rate_limited:'Retrieval rate limited',retrieval_network_failed:'Retrieval network failure',insufficient_candidates:'Insufficient reference literature',insufficient_parsing:'Insufficient parsed full texts',insufficient_extractions:'Insufficient extracted contributions',screening_incomplete:'Screening incomplete (pending candidates)',scope_review_required:'Scope review (eligible count exceeds suggested maximum)',taxonomy_review_required:'Taxonomy review required',taxonomy_resume_required:'Taxonomy construction can resume',model_failure:'Model request or output failed',other:'Construction failed'};
// Historical runs show frozen literature settings and preflight results, never current global settings substituted for historical values.
function literatureRunBlock(run){
  const snap=run?.literature_snapshot;
  if(!snap?.recorded) return '';
  const creds=Object.entries(snap.credentials||{}).map(([name,item])=>`<li>${esc(LIT_LABELS[name]||name)} · ${item.key_set?'Authenticated':'Anonymous'}(${esc(item.source_label||item.source||'')})</li>`).join('');
  const preflight=run?.literature_preflight;
  const preflightLine=preflight?.results?.length
    ?`<p><b>Startup preflight (${esc(preflight.checked_at||'')})</b>: ${preflight.results.map(item=>`${esc(LIT_LABELS[item.source]||item.source)} ${esc(LIT_PREFLIGHT_LABELS[item.status]||item.status)}`).join('; ')}${preflight.partial?' · Some sources accessible; coverage may be limited':''}${preflight.unpaywall?.enabled?' · Unpaywall enabled for construction; not checked separately':''}</p>`
    :'<p><b>Startup preflight</b>: Not recorded (this run predates literature preflight).</p>';
  return `<div class="run-model-snapshot run-lit-snapshot"><b>Literature settings used in this run (frozen at startup)</b>
    <p>Retrieval sources: ${esc((snap.database_labels||snap.databases||[]).join(', '))} · Years ${esc(snap.start_year)}–${esc(snap.end_year)} · Unpaywall email: ${snap.unpaywall_enabled?'Enabled':'Not enabled'}${snap.captured?` · Effective from ${esc(snap.captured)}`:''}</p>
    <ul>${creds}</ul>
    ${preflightLine}
    <p>Preflight checks API reachability only. Full-text counts are known after download and parsing; configured or checked does not mean construction is complete.</p>
  </div>`;
}
// Display failures consistently: stage,  → failure type,  → suggested action,  → and original error text.
function failureBlock(run){
  const label=run?.error_category&&ERROR_CATEGORY_LABELS[run.error_category];
  if(!label&&!run?.error_advice) return '';
  const paused=Boolean(run?.resume?.available)||['screening_incomplete','screening_insufficient','screening_scope_review_required','taxonomy_review_required','taxonomy_paused'].includes(run?.status);
  return `<div class="run-failure">
    ${label?`<p><b>${paused?'Current status':'failure type, '}</b>: ${esc(label)}${run.stage?` · Stage: ${esc(run.stage)}`:''}</p>`:''}
    ${run?.error_advice?`<p><b>suggested action, </b>: ${esc(run.error_advice)}</p>`:''}
  </div>`;
}
const shown = value => (value===null||value===undefined) ? 'Not recorded' : String(value);
function statisticsBlock(run){
  const s=run?.statistics;
  if(!s?.recorded) return '';
  const r=s.retrieval||{}, f=s.screening||{}, b=s.build||{};
  const rate=(f.eligible_pass_rate===null||f.eligible_pass_rate===undefined)?'Not recorded':`${(Number(f.eligible_pass_rate)*100).toFixed(1)}%`;
  return `<div class="run-model-snapshot"><b>Literature statistics by stage</b>
    <p>Retrieval: database results ${shown(r.returned_records)} records · After source filtering ${shown(r.source_filtered_records)} records · After local term filtering ${shown(r.local_retained_records)} records · Deduplicated candidates ${shown(r.merged_candidates)} papers</p>
    <p>Screening: reviewed this round ${shown(f.screened_this_round_count)} · Reviewed overall ${shown(f.screened_cumulative_count)} · Pending ${shown(f.pending_record_count)} · Eligible ${shown(f.eligible_record_count)} · Selected for full text ${shown(f.selected_for_build_count)} · Acceptance rate ${rate}</p>
    <p>Construction: ${b.started?`Download ${shown(b.downloaded_pdf_count)} · Parsing ${shown(b.parsed_paper_count)} · Contribution extraction ${shown(b.extracted_paper_count)} · Admission ${shown(b.admitted_paper_count)} · <b>Final collection ${shown(b.final_space_paper_count)}</b>`:'Not constructed'}</p>
  </div>`;
}
function resumeBlock(run,root){
  const state=run?.resume;
  if(!state?.status) return '';
  const c=state.counts||{};
  const actions=state.actions||[];
  const pending=c.pending_record_count;
  const scope=state.status==='screening_scope_review_required';
  const insufficient=state.status==='screening_insufficient';
  const taxonomy=state.status==='taxonomy_review_required'||String(state.status).startsWith('taxonomy_');
  if(!actions.length && !insufficient && !taxonomy) return '';
  const busy=run.status==='queued'||run.status==='running';
  return `<div class="run-failure run-resume">
    <p><b>Construction progress</b>: ${esc(state.message||state.status)}${run.error_category?' · The outer run status is retained for compatibility; use the underlying manifest as the source of truth':''}</p>
    <p>Reviewed this round ${shown(c.screened_this_round_count)} · Reviewed overall ${shown(c.screened_cumulative_count)} · Pending ${shown(pending)} · Eligible overall ${shown(c.eligible_record_count)}${c.min_space_papers!==undefined&&c.min_space_papers!==null?` · Minimum required ${esc(c.min_space_papers)}`:''}</p>
    ${scope?`<p>Area: ${esc(run.space_sources?.construction?.domain||'Not recorded')} · Suggested maximum ${shown(c.max_space_papers)} · Eligible ${shown(c.eligible_record_count)} · Acceptance rate ${c.eligible_pass_rate===undefined?'Not recorded':`${(Number(c.eligible_pass_rate||0)*100).toFixed(1)}%`}</p>`:''}
    ${taxonomy?`<p>The taxonomy was archived but not frozen. Quality reports and checkpoints distinguish this from network or model failures.</p>`:''}
    <p>${state.scope_card?file(root,state.scope_card,'View ScopeCard'):''} ${state.screening_report?file(root,state.screening_report,'View screening report'):''} ${state.eligible_records?file(root,state.eligible_records,'View all eligible papers'):''} ${state.build_report?file(root,state.build_report,'View taxonomy construction report'):''}</p>
    ${actions.length?`<div class="asset-actions">${actions.map(a=>`<button class="primary" data-resume-run="${esc(run.id)}" data-resume-action="${esc(a.id)}" ${busy?'disabled':''}>${esc(a.label)}</button>`).join('')}</div>`:`<p>Pending candidates: ${shown(pending)}. The run cannot resume. Review details or add materials and screen again.</p>`}
  </div>`;
}
const runBase=(base,tid,rid)=>`${base}/evaluations/${encodeURIComponent(tid)}/runs/${encodeURIComponent(rid)}`;
const link=(href,label)=>`<a class="text-action" href="${esc(href)}" target="_blank" rel="noopener">${esc(label)}</a>`;
const file=(base,path,label=path)=>link(`${base}/files/${path.split('/').map(encodeURIComponent).join('/')}`,label);
export function selectedRun(view,module,selections={}) {
  const records=(view.runs||[]).filter(r=>r.module===module);
  return records.find(r=>r.id===selections[module])||records[0]||null;
}
export function runPanel(view,module,selections,base,body) {
  const records=(view.runs||[]).filter(r=>r.module===module),run=selectedRun(view,module,selections),ready=view.readiness?.modules?.[module]||view.readiness?.[module];
  const latest=records[0],enabled=view.config?.[module]?.enabled; const active=latest&&['queued','running'].includes(latest.status);
  const root=run?runBase(base,view.id,run.id):'';
  const ss=run?.space_sources;
  const construction=ss?.construction;
  const seed=construction?.seed_paper;
  const ideaSourceLabel=construction?(construction.idea_source==='paper'?`Paper extraction${seed?.title?` · ${seed.title}`:''}`:'User input'):'';
  const domainSourceLabel=construction?.domain_source==='user'?'User specified':construction?.domain_source==='inferred_from_paper'?'Derived from the paper and passed explicitly':construction?.domain_source==='inferred'?'Automatically inferred':'Awaiting inference';
  const buildIdea=construction?.idea||{};
  const paperContribution=construction?.paper_contribution;
  const domainSeed=construction?.domain_seed;
  const seedText=v=>v?`Title: ${esc(v.title||'')}; Problem: ${esc(v.problem_text||'')}; Solution: ${esc(v.solution_text||'')}`:'Not recorded';
  const space=ss?`<div class="space-sources">${construction?`<p><b>Landscape construction input</b>: ${esc(ideaSourceLabel||'Not recorded')} · ${esc(construction.build_input==='domain_seed'?'Domain-level construction description':construction.build_input==='manual_idea'?'User input idea':'Main paper contribution')}${seed?` · Seed paper <code>${esc(seed.paper||'')}</code>(Content identifier <code>${esc(seed.sha256||'')}</code>)`:''}</p>
    <p><b>Domain-level description (for retrieval, ScopeCard, and screening)</b>: ${seedText(domainSeed?.idea||buildIdea)} · Area ${esc(construction.domain||'Awaiting inference')}(${esc(domainSourceLabel)})</p>
    ${construction.idea_source==='paper'?`<p><b>Main contribution (for assessing this paper only)</b>: ${seedText(paperContribution)}</p>`:''}`:'<p><b>Landscape construction input</b>: This run reused an existing landscape without constructing a new one.</p>'}<p><b>Assessment target</b>: ${esc(ss.evaluation?.input||'')} · ${esc(ss.evaluation?.paper||ss.evaluation?.idea?.title||ss.evaluation?.idea?.problem_text||'')}${ss.evaluation?.reused_seed_extraction?' · Reused the seed extraction; no duplicate extraction':''}</p></div>`:'';
  const snapshot=run?.model_snapshot;
  const snapshotBlock=snapshot?.recorded
    ?`<div class="run-model-snapshot"><b>Models used in this run</b><ul>${(snapshot.roles||[]).map(role=>`<li>${esc(role.label)} · ${esc(role.source_label)} · Model <code>${esc(role.model||'Not recorded')}</code> · URL <code>${esc(role.base_url||'Not recorded')}</code></li>`).join('')}</ul>${Object.keys(snapshot.steps||{}).length?`<p>Reasoning-stage models: ${Object.entries(snapshot.steps).map(([key,value])=>`${esc(key)}=<code>${esc(value)}</code>`).join('; ')}</p>`:''}${snapshot.resolution?`<p>${esc(snapshot.resolution)}</p>`:''}</div>`
    :`<p class="run-model-snapshot is-missing"><b>Models used in this run</b>: Not recorded ${esc(snapshot?.detail||'(This run predates model snapshots)')}</p>`;
  const literatureBlock=module==='novelty'?literatureRunBlock(run):'';
  const problems = [...(ready?.material_errors || []), ...(ready?.runtime_errors || []), ...(ready?.environment_errors || [])];
  const runLabel = item => {
    const created = new Date(item.created);
    const pad = n => String(n).padStart(2, '0');
    const timestamp = Number.isNaN(created.getTime()) ? '' :
      [created.getFullYear(), pad(created.getMonth() + 1), pad(created.getDate())].join('-') +
      ' ' + pad(created.getHours()) + ':' + pad(created.getMinutes());
    const mode = item.result?.offline || item.inputs?.settings?.offline ? 'Offline preview' : item.mode;
    return [timestamp, mode, statusLabel(item.status), String(item.id).slice(0, 8)].filter(Boolean).join(' · ');
  };
  const runPicker = records.length ? `<label class="run-picker">
    <span class="eyebrow">DISPLAYED RUN</span>
    <select data-run-selection="${module}">
      ${records.map(item=>`<option value="${esc(item.id)}" ${item.id===run.id?'selected':''}>${esc(runLabel(item))}</option>`).join('')}
    </select>
  </label>` : '';
  const runDetails = run ? `<details class="run-details">
    <summary>Run details and logs</summary>
    <p>Run ID <code>${esc(run.id)}</code></p>
    ${detail('Run inputs',run.inputs)}
    ${snapshotBlock}${literatureBlock}
    ${detail('Recent events',run.events)}
    <div class="asset-actions">${file(root,'logs/run.log','Assessment log')}${file(root,'logs/worker.log','Supervisor log')}</div>
  </details>` : '';
  return `<section class="result-stack">
  <article class="content-card run-controls">
    <div class="run-toolbar">${runPicker}
      ${enabled?`<button class="primary" data-run-module="${module}" data-rerun="${Boolean(latest)}" ${active?'disabled':''}>${active?'Module running':latest?'Create a new run':'Start module'}</button>`:'<span>Enable this module in the intake settings.</span>'}
    </div>
    ${problems.length ? `<p class="run-error">${problems.map(esc).join('; ')}</p>` : ''}
    ${run?`${active && run.stage ? `<p>Current stage: ${esc(run.stage)}</p>` : ''}
    ${runDetails}${failureBlock(run)}${resumeBlock(run,root)}${statisticsBlock(run)}
    ${run.error?`<p class="run-error">${esc(run.error)}</p>`:''}
    ${run.detail_error?`<p class="run-error">Could not load details: ${esc(run.detail_error)} <button class="quiet" data-retry-run="${esc(run.id)}">Retry loading details</button></p>`:''}
    ${module==='novelty'?`<p>Landscape preparation: ${esc(run.build_status)} · Input assessment: ${esc(run.evaluation_status)}</p>${space}`:''}`:''}
  </article>
  ${run?.result?body(run.result,root,run):`<article class="content-card"><p>No findings published yet. Other completed modules and historical runs remain accessible.</p></article>`}
  ${run?`<article class="content-card"><h3>Original run outputs</h3><div class="artifact-links">${(run.artifacts||[]).map(path=>file(root,path)).join('')}</div></article>`:''}</section>`;
}
export function fidelityResult(data,root) {
  const levels={black:'Consistent',half:'Partially Consistent',white:'Inconsistent or unconfirmed'};
  return `<article class="content-card"><p>Each block includes a grade, a review flag, and supporting evidence. An unscored block may still have an implementation.</p><p>Run completeness: ${esc(JSON.stringify(data.execution?.run_complete??null))}</p></article>${(data.blocks||[]).map(b=>`<article class="content-card fidelity-block" data-block-id="${esc(b.block_id)}"><code>${esc(b.block_id)}</code><h2>${esc(b.block_name)}</h2><div class="result-columns"><div><b>Final grade</b><p class="saved-level">${esc(levels[b.level]||'Insufficient evidence · Not scored')}</p></div><div><b>Review needed</b><p class="saved-review">${esc(JSON.stringify(b.review_required??null))}</p></div><div><b>Original score</b><p>${esc(b.score??'Not scored')}</p></div></div><p>Evidence gate: ${esc(JSON.stringify(b.white_fact_gate??null))}</p><p>${esc((b.reasons||[]).join('; '))}</p>${(b.locations||[]).map(loc=>`<p>${link(root+'/source?location='+encodeURIComponent(loc),loc)}</p>`).join('')||'<p>The module did not publish locatable source references.</p>'}${detail('Original claims and evidence fields',b.commitment_judgments)}</article>`).join('')}`;
}
function readablePlan(data, root, run) {
  const preview = data.offline === true || run?.inputs?.settings?.offline === true || data.planned_experiments?.planning_mode === 'offline_preview';
  const plan = data.planned_experiments || {};
  const groups = [
    ['main_experiments', 'Main experiments'],
    ['ablation_experiments', 'Ablation experiments'],
    ['auxiliary_experiments', 'Supplementary experiments'],
  ];
  const total = groups.reduce((n, [key]) => n + (plan[key] || []).length, 0);
  const list = value => Array.isArray(value) ? value : value ? [value] : [];
  const itemText = value => typeof value === 'string' ? value : JSON.stringify(value);
  const items = (values, ordered = false) => {
    const tag = ordered ? 'ol' : 'ul';
    return `<${tag}>${list(values).map(value => `<li>${esc(itemText(value))}</li>`).join('')}</${tag}>`;
  };
  const section = (title, values, ordered = false) =>
    list(values).length ? `<h3>${esc(title)}</h3>${items(values, ordered)}` : '';
  const metrics = new Map(list(plan.metrics).filter(m => m?.canonical_key).map(m => [m.canonical_key, m.name]));
  const interfaces = new Map(list(plan.experiment_interface).map(x => [x.experiment_id, x]));
  const experiment = e => {
    const spec = interfaces.get(e.experiment_id);
    const expected = list(spec?.expected_metrics).map(key => metrics.get(key) || key);
    const reportedMetrics = list(e.factors?.metrics);
    const claims = list(spec?.claim_ids).map(id => plan.reference_catalog?.claims?.[id] || id);
    return `<details class="plan-experiment">
      <summary><code>${esc(e.experiment_id)}</code> ${esc(e.name)}</summary>
      <p>${esc(e.description || e.objective || '')}</p>
      ${section('Related claims', claims)}
      ${section('Metrics', reportedMetrics.length ? reportedMetrics : expected)}
      ${section('Controls', e.factors?.controls)}
      ${section('Procedure', e.procedure, true)}
      ${section('Expected evidence (not measured)', e.expected_evidence)}
    </details>`;
  };
  const cards = groups.map(([key, title]) => `<article class="content-card">
    <h2>${title}</h2>${list(plan[key]).map(experiment).join('') || '<p>No items generated.</p>'}
  </article>`).join('');
  const summary = groups.map(([key, title]) => {
    const n = list(plan[key]).length;
    return `<div><b>${n}</b><p>${n === 1 ? title.slice(0, -1) : title}</p></div>`;
  }).join('');
  const context = [
    ['Claims from the proposal', plan.claims],
    ['Proposed baselines', plan.baselines],
    ['Information to confirm', plan.missing_information],
  ].filter(([, rows]) => list(rows).length).map(([heading, rows]) =>
    `<details class="plan-experiment"><summary>${heading}</summary>${items(rows)}</details>`
  ).join('');
  return `<article class="content-card plan-summary">
    <span class="eyebrow">${preview ? 'OFFLINE PREVIEW' : 'GENERATED EVALUATION PLAN'}</span>
    <h2>${total} proposed ${total === 1 ? 'experiment' : 'experiments'}</h2>
    <p>${preview ? 'This deterministic preview uses the bundled vectors without a model API call. ' : 'The plan describes how to test the research claims. '}No experiments ran during planning.</p>
    <div class="result-columns">${summary}</div>
    <div class="asset-actions">${file(root,'output/to_plan/evaluation_plan.md','Read plan report')}${file(root,'output/to_plan/evaluation_plan.json','Download structured plan')}</div>
  </article>
  ${cards}
  <article class="content-card"><h2>Planning context</h2>${context}${detail('Full structured plan',plan)}</article>`;
}

export function effectivenessResult(data,root,run) {
  if(data.mode==='plan') return readablePlan(data,root,run);
  if(data.mode!=='paper') return '<article class="content-card"><h2>Unsupported assessment mode</h2><p>Choose paper coverage or evaluation planning.</p></article>';
  return `<article class="content-card"><h2>${esc(data.conclusion||'No coverage findings yet')}</h2><p>This view compares reported experiments with independently generated validation requirements. ResearchEva does not rerun these experiments.</p><div class="asset-actions">${file(root,'output/plan.json','Independently generated validation plan')}${file(root,'output/author_experiments.json','Experiments extracted from the paper')}${file(root,'output/assessment.json','Original coverage judgments')}${file(root,'output/paper_source.json','Original paper paragraphs')}</div>${detail('Complete independently generated plan',data.plan)}${detail('Reported experiment list',data.author_experiments)}</article>${(data.requirements||[]).map(req=>{
    const assessment=(data.assessments||[]).find(a=>a.system_experiment_id===req.experiment_id),authors=(data.author_experiments||[]).filter(a=>assessment?.author_experiment_ids?.includes(a.experiment_id));
    return `<article class="content-card effectiveness-requirement" data-requirement="${esc(req.experiment_id)}"><code>${esc(req.experiment_id)}</code><h2>${esc(req.name)}</h2><p>${esc(req.description)}</p><h3 class="coverage">${esc(assessment?.coverage||'No coverage judgments yet')}</h3>${link(root+'/requirements/'+encodeURIComponent(req.experiment_id),'Trace requirements, reported experiments, and paper evidence')}${detail('Original system validation requirements',req)}${detail('Corresponding reported experiments',authors)}${Object.entries(assessment?.criteria||{}).map(([dimension,item])=>`<section class="criterion"><b>${esc(dimension)} · aligned=${esc(JSON.stringify(item.aligned))}</b><p>${esc(item.reason)}</p>${(item.reference_evidence||[]).map(e=>`<blockquote><code>${esc(e.paragraph_id)}</code> ${esc(e.quote)}</blockquote>`).join('')}${detail('Original plan-side evidence',item.generated_evidence)}</section>`).join('')}${detail('Original coverage judgments',assessment)}</article>`;
  }).join('')}`;
}
function evidence(items) {return (items||[]).map(e=>`<blockquote><b>${esc(e.paper_id||e.title)}</b> ${esc(e.quote)}<small>${esc(e.source_location||'')}</small></blockquote>`).join('');}
export function noveltyResult(data,root,run) {
  const space=data.space||{}, all=[...(space.problems||[]),...(space.solutions||[])];
  const tree=(nodes,label)=>{
    const visit=(node,seen=new Set())=>seen.has(node.node_id)?'':`<li id="node-${esc(node.node_id)}"><details open><summary><code>${esc(node.node_id)}</code> ${esc(node.label)} · ${esc(node.node_kind)}</summary><p>${esc(node.definition)}</p>${evidence(node.evidence)}<ul>${nodes.filter(n=>n.parent_id===node.node_id).map(n=>visit(n,new Set([...seen,node.node_id]))).join('')}</ul></details></li>`;
    return `<article class="content-card"><h2>${label}</h2><ul class="taxonomy-tree">${nodes.filter(n=>!n.parent_id).map(n=>visit(n)).join('')||'<li>Landscape not published</li>'}</ul></article>`;
  };
  return `<article class="content-card"><h2>Frozen landscape used in this run</h2><code>${esc(data.space_identity?.sha256||'Not frozen')}</code>${detail('Landscape identity, provenance, and validation',data.space_identity)}</article><div class="source-split taxonomy-columns">${tree(space.problems||[],'Problem tree')}${tree(space.solutions||[],'Solution tree')}</div><article class="content-card"><h2>Paper contributions linking the two taxonomies</h2>${(space.edges||[]).map(edge=>`<section id="edge-${esc(edge.edge_id)}" class="contribution-edge" data-edge="${esc(edge.edge_id)}"><code>${esc(edge.edge_id)}</code><p>${esc(edge.problem_leaf_id)} → ${esc(edge.relation_type)} → ${esc(edge.solution_leaf_id)}</p><p>Paper ${esc(edge.paper_id)} · Contributions ${esc(edge.contribution_id)} · ${esc(edge.validation_level)}</p>${evidence(edge.evidence)}${detail('Original contribution links',edge)}</section>`).join('')||'<p>No published contribution links.</p>'}</article>${(data.cases||[]).map((c,i)=>{
    const decision=c.evaluation?.decision||{}, pm=decision.problem_match||{},sm=decision.solution_match||{},rm=decision.relationship_match||{};
    return `<article class="content-card novelty-match"><h2>${esc(decision.verdict||c.summary?.error||'No matching findings yet')}</h2><div class="result-columns"><div><b>Problem matching</b><p><a href="#node-${encodeURIComponent(pm.leaf_id||'')}">${esc(pm.leaf_id)}</a> · ${esc(pm.verdict||pm.status||pm.match_type||'')}</p></div><div><b>Solution matching</b><p><a href="#node-${encodeURIComponent(sm.leaf_id||'')}">${esc(sm.leaf_id)}</a> · ${esc(sm.verdict||sm.status||sm.match_type||'')}</p></div><div><b>Contribution links</b><p><a href="#edge-${encodeURIComponent(rm.edge_id||'')}">${esc(rm.edge_id)}</a> · ${esc(rm.verdict||rm.status||'')}</p></div></div>${link(root+'/matches/'+i,'Trace matches, taxonomy nodes, contribution links, and sources')}${detail('Original problem-match judgments',pm)}${detail('Original solution-match judgments',sm)}${detail('Original contribution-link judgments',rm)}${detail('Original novelty and evidence-completeness judgments',decision.novelty_assessment)}${detail('Original assessment report (including node and source snapshots)',c.report)}</article>`;
  }).join('')}`;
}
export function unifiedView(view,selections,base,scoreState={}) {
  return `${compositeScoreView(view,scoreState,base)}<section class="result-stack"><article class="content-card"><h2>Three-dimensional report</h2><p>Each module retains its run status, findings, and evidence. Composite scores are published only when all three dimensions have formal scores. Each download links to a specific run.</p><p><b>Report status</b>: ${esc(view.report?.summary||'Waiting for module run')}</p><p>${(view.report?.dimensions||[]).map(x=>`${esc(labels[x.module]||x.module)} · ${esc(statusLabel(x.status))}`).join('<br>')}</p><div class="asset-actions">${link(`${base}/evaluations/${view.id}/unified-report`,'Download integrated Markdown')}${link(`${base}/evaluations/${view.id}/unified-report?format=json`,'Download integrated JSON')}${link(`${base}/evaluations/${view.id}/report-bundle`,'Download all historical reports')}</div></article>${Object.keys(labels).map(m=>{
    const run=selectedRun(view,m,selections),root=run?runBase(base,view.id,run.id):'';
    return `<article class="content-card"><h2>${labels[m]}</h2><p>${run?statusLabel(run.status):'Not run'} · Currently displayed ${esc(run?.id||'No runs')}</p>${run?.error?`<p class="run-error">${esc(run.error)}</p>`:''}${detail('Original findings and uncertainty',run?.result)}${run?.artifacts?.filter(x=>x.endsWith('.md')||x.endsWith('.json')).map(path=>file(root,path)).join('')||'<p>No module reports available for download.</p>'}</article>`;
  }).join('')}</section>`;
}

function safeAddress(value) {
  const text=String(value||'');
  if(!text)return '';
  try { const url=new URL(text); return `${url.protocol}//${url.host}${url.pathname}`; }
  catch { return text.replace(/\/\/[^/@\s]+@/,'//'); }
}
export function configOverview(cfg, runtime, options={}) {
  if(!runtime) return `<article class="content-card config-overview"><h2>Model configuration overview</h2><p class="run-error">Configuration status is unknown. Try again.</p><button class="quiet" data-action="refresh-runtime">Recheck configuration</button></article>`;
  const profiles=runtime.profiles||{};
  const selected=Object.entries(cfg||{}).filter(([,v])=>v.enabled);
  const blocks=selected.map(([module,value])=>{
    if (module === 'effectiveness' && value.mode === 'plan' && value.offline === true) {
      return '<section><b>Idea Effectiveness · Offline preview</b><p>No model credentials are required for this preview.</p></section>';
    }
    const key=module==='novelty'?`${module}:${value.mode}:${value.input||'paper'}`:`${module}:${value.mode}`;
    const profile=profiles[key]||profiles[`${module}:${value.mode}`];
    if(!profile)return `<section><b>${labels[module]}</b><p>No configuration check is available for ${esc(key)}. Recheck the settings.</p></section>`;
    const deps=(profile.dependencies||[]).map(dep=>`<div class="config-dependency"><b>${esc(dep.label||dep.kind)}</b>${(dep.tasks||[]).length?`<small>Task: ${dep.tasks.map(esc).join(', ')}</small>`:''}<p>URL: <code>${esc(safeAddress(dep.safe_base_url||dep.base_url)||'Not configured')}</code> · Source: ${esc(dep.base_url_source)}</p><p>Model: <code>${esc(dep.model)}</code> · Source: ${esc(dep.model_source)}</p>${dep.credential_name?`<p>Credential: <code>${esc(dep.credential_name)}</code>${dep.overridden_by_selection?' · This selection overrides stage-specific model variables':''}</p>`:''}<p>Key source: <code>${esc(dep.api_key_env)}</code> · ${dep.api_key_configured?'Configured (connectivity not verified)':'Missing'}</p></div>`).join('');
    return `<section><b>${labels[module]} · ${esc(profile.mode)}${module==='novelty'?` · ${esc(profile.input||value.input||'paper')} Input`:''}</b>${deps}${(profile.missing||[]).length?`<p class="run-error">Missing: ${profile.missing.map(esc).join('; ')}</p>`:'<p>Configuration fields exist, but connectivity has not been tested. Routine polling does not call the model.</p>'}</section>`;
  }).join('');

  return `<article class="content-card config-overview"><h2>Model configuration overview</h2><p>To check connectivity, test the selected model under Model connections.</p>${blocks||'<p>No modules selected.</p>'}</article>`;
}

// Composite scoring requires explicit source-run selection. Candidate scores use a different style from formal scores.
const scoreStatusLabel = value => ({scored:'Formal score',provisional:'Provisional',unscorable:'Unscorable',failed:'Failed',queued:'Waiting to run',running:'Scoring',interrupted:'Run interrupted',completed:'Completed'}[value] || value || 'Not scored');
const scoreNumber = value => value === null || value === undefined ? '—' : (typeof value === 'number' ? value.toFixed(1) : String(value));
const moduleNames = { fidelity: 'Code Fidelity', effectiveness: 'Idea Effectiveness', novelty: 'Idea Novelty' };
const formalModuleCount = record => record?.total?.formal_module_count ?? Object.values(record?.modules || {}).filter(item => item?.status === 'scored').length;
function scoreRunOptions(view,module,selected){
  const records=(view.runs||[]).filter(run=>run.module===module);
  return records.map(run=>`<option value="${esc(run.id)}" ${run.id===selected?'selected':''}>${esc(run.id)} · ${statusLabel(run.status)} · ${esc(run.mode)} · ${esc(run.created)}</option>`).join('');
}
function scoreModuleCard(name,item){
  const formal=item?.status==='scored';
  const value=formal?scoreNumber(item.score):scoreNumber(item?.candidate_score);
  return `<article class="content-card score-module ${formal?'is-formal':'is-candidate'}">
    <div class="card-head"><h3>${esc(moduleNames[name])}</h3><span class="score-status ${esc(item?.status||'')}">${esc(scoreStatusLabel(item?.status))}</span></div>
    <p class="score-number ${formal?'':'candidate'}">${esc(value)}${formal?'':`<small> ${esc(scoreStatusLabel(item?.status))}</small>`}</p>
    <p>Formal score: ${esc(scoreNumber(item?.score))} · Candidate score: ${esc(scoreNumber(item?.candidate_score))}</p>
    ${item?.proxy?.formal===false?`<p class="score-warning"><strong>Novelty proxy (informal reference) ${esc(scoreNumber(item.proxy.display))} / 100</strong><br>R Unknown; original-weight coverage 70%.Formula:  (0.20 × P + 0.50 × M) ÷ 0.70.</p>`:''}
    ${(item?.reasons||[]).map(reason=>`<p class="run-error">${esc(reason)}</p>`).join('')}
    ${(item?.warnings||[]).map(reason=>`<p class="score-warning">${esc(reason)}</p>`).join('')}
  </article>`;
}
function scoreApplicabilityForm(result){
  if(!result) return '';
  return (result.effectiveness?.requirements||[]).map(req=>`<details class="score-requirement" data-applicability-requirement="${esc(req.requirement_id)}"><summary>${esc(req.requirement_id)} · ${esc(scoreNumber(req.score))} points · Record applicability review</summary>
      <div class="score-applicability-form">
        <label class="multi-field"><b>Decision</b><select data-applicability-decision><option value="included">Confirm inclusion</option><option value="excluded">Exclude as inapplicable</option></select></label>
        <label class="multi-field"><b>Reason</b><input data-applicability-reason placeholder="Required" /></label>
        <label class="multi-field"><b>Evidence</b><input data-applicability-evidence placeholder="Review evidence or source location" /></label>
        <label class="multi-field"><b>Reviewer</b><input data-applicability-reviewer placeholder="Name/Identifier" /></label>
        <button class="quiet" data-save-applicability="${esc(req.requirement_id)}">Save review without changing original results)</button>
        <p class="score-note">After saving, start composite scoring again to generate a new snapshot-based record. Forced rescoring is unnecessary.</p>
      </div></details>`).join('');
}
function scoreFidelityTable(fidelity,ruleVersion){
  const coverage=fidelity?.coverage;
  const blend=['composite-scoring-1.5.0','composite-scoring-1.6.0'].includes(ruleVersion)||coverage?.block_mean_score!=null||coverage?.block_min_score!=null;
  const penalty=ruleVersion==='composite-scoring-1.6.0'||coverage?.critical_missing_block_ids!=null;
  const formula=blend?'The score gives equal weight to the mean and minimum block scores.':'Each published block score receives the same weight.';
  const breakdown=blend?`<p>Mean block score ${esc(scoreNumber(coverage?.block_mean_score))} · Minimum block score ${esc(scoreNumber(coverage?.block_min_score))} · Weakest block ID ${esc((coverage?.min_block_ids||[]).join(', ')||'—')}</p>`:'';
  return `<article class="content-card"><h3>Fidelity Capability Blocks</h3><p>${formula} ${penalty?'Scores for blocks missing core claims are halved before aggregation.':''} Numeric scores do not replace the original grades or conflict findings.</p>${breakdown}<table class="score-table"><thead><tr><th>Capability Block</th><th>Original value</th>${penalty?'<th>Adjusted block score</th>':''}<th>Grade</th><th>Review needed</th><th>Conflict</th><th>Note</th></tr></thead><tbody>${(fidelity?.blocks||[]).map(block=>`<tr><td>${esc(block.block_id)} ${esc(block.block_name||'')}</td><td>${esc(block.adjusted_score??'—')}</td>${penalty?`<td>${esc(block.effective_score??'—')}</td>`: ''}<td>${esc(block.level||'Not scored')}</td><td>${esc(String(block.review_required))}</td><td>${esc((block.conflicts||[]).map(x=>x.reason||x.source).join('; ')||'None')}</td><td>${block.review_hint?`<span class="score-warning">${esc(block.review_hint)}</span>`:'—'}</td></tr>`).join('')}</tbody></table></article>`;
}
function scoreEffectivenessTable(effectiveness,result){
  const dimensions=['claim','objective','factors','procedure'];
  const rows=(effectiveness?.requirements||[]).map(req=>`<tr><td>${esc(req.requirement_id)}</td>${dimensions.map(dim=>`<td>${esc(String(req.criteria?.[dim]?.aligned))}</td>`).join('')}<td>${esc(scoreNumber(req.score))}</td><td>${esc((req.author_experiment_ids||[]).join(', ')||'No match')}</td></tr>`).join('');
  const exclusions=(effectiveness?.applicability||[]).map(record=>`<p>${esc(record.requirement_id)} · ${esc(record.decision)} · ${esc(record.reason)} · ${esc(record.reviewer)} · ${esc(record.created)}</p>`).join('');
  const flags=(effectiveness?.applicability_flags||[]).map(flag=>`<p class="score-warning">${esc(flag.requirement_id)} · ${esc(flag.field)} · ${esc(flag.rule_id)}: ${esc(flag.text)}</p>`).join('');
  const snapshot=result?.applicability_snapshot;
  const coverage=effectiveness?.coverage;
  const dedup=coverage?.deduplicated_count>0?`<p class="score-note">Before deduplication ${esc(coverage.raw_requirement_total)} items · Removed ${esc(coverage.deduplicated_count)} duplicate validation requirements · Retained ${esc(coverage.requirement_total)} items</p>`:'';
  return `<article class="content-card"><h3>Four coverage criteria</h3><p>Reported experiments in the paper ${esc(effectiveness?.coverage?.author_experiment_total??'—')} · Applicable requirements K=${esc(effectiveness?.coverage?.applicable_total??'—')} · Full coverage rate ${esc(scoreNumber(effectiveness?.coverage?.full_coverage_display))}%</p>${dedup}<table class="score-table"><thead><tr><th>Requirement</th><th>Claim</th><th>Objective</th><th>Factors</th><th>Procedure</th><th>Score</th><th>Matching experiments</th></tr></thead><tbody>${rows}</tbody></table>${(effectiveness?.reason_contradictions||[]).map(x=>`<p class="score-warning">${esc(x.requirement_id)} · ${esc(x.dimension)}: ${esc(x.text)}</p>`).join('')}${flags?`<h3>Benchmark-applicability questions triggered by source rationales</h3>${flags}`:''}${snapshot?`<p class="score-note">Fixed applicability snapshot for this score: ${esc((snapshot.records||[]).length)} records · Effectiveness run <code>${esc(snapshot.source_run_id||'')}</code></p>`:''}${exclusions?`<h3>Applicability review records</h3>${exclusions}`:''}</article>`;
}
function scoreNoveltyTable(novelty){
  const rows=['P','M','R'].map(code=>{
    const item=novelty?.dimensions?.[code]||{};
    const tier=item.score===null?'Unknown':scoreNumber(item.score);
    const cap=item.capped_from==null?'':`(Original record ${scoreNumber(item.capped_from)})`;
    return `<tr><td>${esc(code)} ${esc(item.label||'')}</td><td>${esc(tier+cap)}</td><td>${esc(item.weight??'')}</td><td>${esc(scoreNumber(item.weighted_contribution))}</td><td>${esc(item.justification||item.reason||'')}</td></tr>`;
  }).join('');
  return `<article class="content-card"><h3>Novelty components</h3><table class="score-table"><thead><tr><th>Component</th><th>Tier</th><th>Weight</th><th>Weighted contribution</th><th>Reason</th></tr></thead><tbody>${rows}</tbody></table>${novelty?.failure_detail?detail('Scoring failure details',novelty.failure_detail):''}${detail('Novelty model records and input hashes',novelty?.model)}${detail('Reference landscape identity',novelty?.reference_space)}${detail('Source relation status and reproduction findings',novelty?.attribution)}${detail('Complete component evidence explanations',novelty?.dimensions)}</article>`;
}
export function compositeScoreView(view,scoreState={},base=''){
  const score=scoreState||{},records=score.records||[],selected=records.find(x=>x.id===score.selected)||records[0]||null;
  const recordDetail=selected&&score.detail?.id===selected.id?score.detail:null,result=recordDetail?.result||null;
  const latest=module=>selectedRun(view,module,{});
  const defaultModel=(()=>{
    const run=(view.runs||[]).find(x=>x.module==='novelty');
    const role=(run?.model_snapshot?.roles||[]).find(x=>x.role==='novelty_reasoning');
    return role?.model||'';
  })();
  const total=result?.total||selected?.total||{};
  const totalText=total.score!==null&&total.score!==undefined?scoreNumber(total.score):'Composite score unavailable';
  const totalCandidate=total.candidate_score!==null&&total.candidate_score!==undefined&&total.score===null?`Candidate total (provisional) ${scoreNumber(total.candidate_score)}`:'';
  const sourceSelects=['fidelity','effectiveness','novelty'].map(module=>{
    const chosen=(score.sources||{})[module]||latest(module)?.id;
    return `<label class="multi-field"><b>${esc(moduleNames[module])} · Source run</b><select data-score-source="${module}">${scoreRunOptions(view,module,chosen)||'<option value="">No available runs</option>'}</select></label>`;
  }).join('');
  const recordSelect=records.length?`<article class="content-card"><label class="multi-field"><b>Score records</b><select data-score-select>${records.map(record=>`<option value="${esc(record.id)}" ${record.id===selected?.id?'selected':''}>${esc(record.id)} · Job status: ${esc(scoreStatusLabel(record.job_status||record.status))} · Formal component scores ${esc(formalModuleCount(record))}/3 · Total: ${esc(scoreStatusLabel(record.total?.status))} ${esc((record.total?.blockers||[]).join('; '))} · ${esc(record.created)} · Total ${esc(record.total?.score===null||record.total?.score===undefined?'Not available yet':scoreNumber(record.total.score))}</option>`).join('')}</select></label>
      <div class="asset-actions">${selected?`${link(`${base}/evaluations/${view.id}/scores/${encodeURIComponent(selected.id)}/report`,'Download score report Markdown')}${link(`${base}/evaluations/${view.id}/scores/${encodeURIComponent(selected.id)}/report?format=json`,'Download score JSON')}`:''}</div></article>`:'';
  return `<section class="result-stack composite-score">
    <article class="content-card score-hero ${total.status==='scored'?'is-formal':'is-candidate'}">
      <span class="eyebrow">COMPOSITE SCORE · ${esc(result?.rule_version||selected?.rule_version||'Scoring rules')}</span>
      <h2>Three-dimensional composite research score</h2><p>Job status: ${esc(scoreStatusLabel(selected?.job_status||selected?.status))} · Formal component scores ${esc(total.formal_module_count??formalModuleCount(selected))}/3 · Total: ${esc(scoreStatusLabel(total.status))} ${esc((total.blockers||[]).join('; '))}</p>
      <p class="score-number ${total.status==='scored'?'':'candidate'}">${esc(totalText)}${total.status==='scored'?'<small> / 100</small>':''}</p>
      ${totalCandidate?`<p class="score-warning">${esc(totalCandidate)}</p>`:''}
      ${total.proxy?.formal===false?`<p class="score-warning"><strong>Composite proxy (informal reference) ${esc(scoreNumber(total.proxy.display))} / 100</strong><br>The weighted harmonic mean combines the fidelity and effectiveness scores with the novelty P/M proxy. R remains unknown.</p>`:''}
      <p>${total.aggregation==='fidelity_gated_weighted_harmonic_mean'?'Discount novelty using the fidelity factor √(F/100), then combine it with fidelity and effectiveness using a weighted harmonic mean':'The formal total uses a weighted harmonic mean to emphasize weaker dimensions'}${total.components?.novelty?.effective_display!=null?` (implementation-adjusted novelty ${esc(scoreNumber(total.components.novelty.effective_display))})`:''}. All three modules require formal scores and matching paper hashes.</p>
      <p><b>Source run</b>: ${['fidelity','effectiveness','novelty'].map(module=>`${esc(moduleNames[module])}=<code>${esc(selected?.source_runs?.[module]||(score.sources||{})[module]||latest(module)?.id||'Not selected')}</code>`).join('; ')}</p>
      ${(total.blockers||[]).length?`<div class="score-warning">${total.blockers.map(esc).join('; ')}</div>`:''}
      ${(total.reasons||[]).map(reason=>`<p class="${total.status==='scored'?'':'score-warning'}">${esc(reason)}</p>`).join('')}
      <div class="score-source-grid">${sourceSelects}<label class="multi-field"><b>Novelty scoring model (empty to reuse the source-run model)</b><input data-score-model value="${esc(score.model || '')}" placeholder="${esc(defaultModel ? `Source run: ${defaultModel}` : 'Service default model')}" /></label></div>
      <div class="asset-actions"><button class="primary" data-score-start>Start composite scoring</button><button class="quiet" data-score-rerun>Rescore (retain history)</button><button class="quiet" data-score-refresh>Refresh score records</button></div>
      <p class="score-note">Scoring reads archived outputs without rerunning the three modules. Novelty model calls run in the background; routine polling does not trigger paid calls.</p>
    </article>
    ${recordSelect}
    ${score.error?`<article class="content-card"><p class="run-error">${esc(score.error)}</p></article>`:''}
    ${result?`<div class="score-module-grid">${scoreModuleCard('fidelity',result.fidelity)}${scoreModuleCard('effectiveness',result.effectiveness)}${scoreModuleCard('novelty',result.novelty)}</div>
      <article class="content-card"><h3>Paper identity and input binding</h3><p>Task paper hash <code>${esc(result.paper?.sha256||'')}</code> · ${result.paper?.consistent?'All three modules match':'Mismatch detected; formal total blocked'}</p><p>Scoring input hash <code>${esc(result.input_sha256||'')}</code> · Weight ${esc(JSON.stringify(result.weights||{}))}</p>${(result.paper?.errors||[]).map(x=>`<p class="run-error">${esc(x)}</p>`).join('')}${detail('Source-run and artifact hashes',result.source_runs)}${detail('Frozen model binding',result.model_binding)}</article>
      ${scoreFidelityTable(result.fidelity,selected?.rule_version||result.rule_version)}
      ${scoreEffectivenessTable(result.effectiveness,result)}
      ${scoreApplicabilityForm(result)}
      ${scoreNoveltyTable(result.novelty)}`:''}
  </section>`;
}
