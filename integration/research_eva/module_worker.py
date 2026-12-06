"""One persistent supervisor per module invocation; outputs never overwrite older runs."""
from __future__ import annotations
import json, os, re, shutil, subprocess, sys, time, hashlib
from pathlib import Path
import psutil
from . import storage as s, runs as r, adapters as a
from . import model_config, execution
from . import module_entry

def _secret_values(env):
    """Every value carried under a credential-like variable name."""
    result=set()
    for name,value in env.items():
        upper=str(name).upper()
        if not str(value).strip() or len(str(value))<=4:
            continue
        if upper.endswith('API_KEY') or upper.endswith('_SECRET') or 'PASSWORD' in upper:
            result.add(str(value))
    return result


def execute(run,command,stage,extra_env=None,remove_env=None):
    rid=run['id']; directory=r.run_dir(run)
    r.update(rid,stage=stage); r.event(rid,stage)
    with (directory/'commands.jsonl').open('a',encoding='utf-8') as out: out.write(json.dumps(model_config.redact_command(command),ensure_ascii=False)+'\n')
    env=r.environment(extra_env)
    for name in (remove_env or []): env.pop(name,None)
    secrets=_secret_values(env)
    proc=subprocess.Popen(command,cwd=directory,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    r.update(rid,child_pid=proc.pid,child_birth=psutil.Process(proc.pid).create_time())
    captured=[]
    try:
        with (directory/'logs'/'run.log').open('a',encoding='utf-8') as log:
            for line in proc.stdout:
                # Never echo a credential that a module includes in an error.
                for secret in secrets: line=line.replace(secret,'[redacted]')
                log.write(line); log.flush(); captured.append(line)
                if len(captured)>4000: captured=captured[-2000:]
                text=line.strip()
                if text:
                    stage_match=re.match(r'\[\d\d:\d\d:\d\d\]\s+(?:start|done|fail)\s+(\S+)',text)
                    phase=re.search(r'=== starting (\w+) ===',text)
                    if stage_match: r.update(rid,stage=stage_match.group(1))
                    elif phase: r.update(rid,stage=phase.group(1))
                    elif run['module']=='novelty' and text.startswith('['): r.update(rid,stage=text[:180])
                    elif run['module']=='effectiveness' and '|' in text: r.update(rid,stage=text.split('|',1)[0][-80:].strip())
                    if stage_match or phase or text.startswith('[') or re.search(r'ERROR|WARNING|error:|Error|Exception|Traceback|\|',text):
                        r.event(rid,text)
        code=proc.wait(); r.update(rid,exit_code=code,child_pid=None,child_birth=None)
        if code: raise RuntimeError(f'Command exited with code {code}; '+''.join(captured[-5:])[-1700:])
        return ''.join(captured)
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            for child in psutil.Process(proc.pid).children(recursive=True): child.kill()
            proc.kill(); proc.wait()

class BuildFailure(ValueError):
    """A construction stop with a user-facing failure category and advice.

    ``run_status`` marks a resumable stop (pending screening, scope review,
    taxonomy review) instead of a hard failure.  The supervisor stores that
    status verbatim and the workbench offers the matching resume action.
    """
    def __init__(self,message,category='other',advice='',run_status=None,build_status=None):
        super().__init__(message)
        self.category=category
        self.advice=advice
        self.run_status=run_status
        self.build_status=build_status


def classify_build_failure(message, phase='build'):
    """Map a novelty construction/evaluation stop to a distinct cause with
    next-step advice, anchored on the *source* of the error.

    Classification rules:
    * the module's own insufficiency ``ValueError`` messages are authoritative
      and checked first;
    * retrieval failures must name a scholarly service host (or the missing
      IEEE key diagnostic) — a bare ``429``/``Unauthorized`` alone is NOT
      retrieval evidence, because model gateways produce the same codes;
    * OpenAI SDK errors and evaluation-phase failures are model errors: during
      ``evaluate`` there is no retrieval at all, so nothing may be reported as
      a literature-service problem.
    """
    text=str(message)
    folded=text.casefold()
    checks=[
        (('eligible papers','screening retained'),'Insufficient candidate literature','Eligible papers fall below the minimum. Expand years or sources under Model connections > Literature services, or lower the minimum before a new run. This does not establish an absence of related work.','insufficient_candidates'),
        (('parsed full texts','pdf failures'),'Insufficient parsed full texts','Parsed papers fall below the minimum, often because PDF downloads or parsing failed. Configure an Unpaywall contact email to improve open-access discovery, or lower the minimum before a new run.','insufficient_parsing'),
        (('complete paper contribution pairs','evidence extraction'),'Insufficient extracted contributions','Too few downloaded papers passed evidence extraction. Lower the minimum or increase the retrieval candidate limit before a new run.','insufficient_extractions'),
    ]
    for needles,category,advice,code in checks:
        if any(needle in folded for needle in needles):
            return BuildFailure(f'[{category}] '+text,code,advice)
    if phase=='evaluate':
        # Assessment accesses only model services, not literature retrieval. Treat failures accordingly
        # so model gateway 429/401/disconnection errors do not misdirect users to literature settings.
        return BuildFailure('[Model request or output failed] '+text,'model_failure','Assessment model request failed or output could not be parsed. Check novelty connection/model settings and run logs, then create a new run. Assessment does not use literature retrieval.')
    scholarly_markers=('api.openalex.org','api.semanticscholar.org','semanticscholar.org/graph','ieeexploreapi.ieee.org','export.arxiv.org','arxiv.org/api','ieee_api_key is not configured')
    if any(marker in folded for marker in scholarly_markers):
        if 'ieee_api_key is not configured' in folded:
            return BuildFailure('[Retrieval authentication failed] '+text,'retrieval_auth_failed','IEEE retrieval is enabled but the child process received no IEEE_API_KEY. Save the IEEE key under Model connections > Literature services, then start a new run.')
        checks=[
            (('429','too many requests'),'Retrieval rate limited','The retrieval service returned HTTP 429. Retry later, or configure a dedicated OpenAlex or Semantic Scholar key before a new run.','retrieval_rate_limited'),
            (('401','403','unauthorized','forbidden'),'Retrieval authentication failed','The retrieval service rejected credentials. Check key validity, expiry, and source compatibility under Literature services, then start a new run.','retrieval_auth_failed'),
            (('nameresolutionerror','connectionerror','maxretryerror','connection refused','failed to establish','httpsconnectionpool','timed out'),'Retrieval network failure','Retrieval connection failed; this is a network issue, not a paper-quality judgment. Check backend networking, proxy, and firewall, or run Check literature services before retrying.','retrieval_network_failed'),
        ]
        for needles,category,advice,code in checks:
            if any(needle in folded for needle in needles):
                return BuildFailure(f'[{category}] '+text,code,advice)
        return BuildFailure('[Retrieval unavailable] '+text,'retrieval_unavailable','Selected services could not complete retrieval. Run Check literature services, inspect each source result, and resolve the issue before a new run.')
    model_markers=('openai','llm','chat completions','chat/completions','model request','llmconfigurationerror','llmoutputparseerror','apikey','api key','base_url','completion')
    if any(marker in folded for marker in model_markers):
        return BuildFailure('[Model request or output failed] '+text,'model_failure','Construction model request failed or output could not be parsed. Check novelty connection/model settings and run logs, then create a new run.')
    return BuildFailure('[Construction failed] '+text,'other','Construction did not publish a frozen landscape. Inspect run logs to identify the stage, then retry in a new run.')


def resolve_seed_inputs(prepared_dir, *, user_domain=''):
    """Read the two independent artifacts produced by prepare-paper-input.

    Returns the field-level description for construction, the paper's own
    contribution for evaluation, and the resolved domain.  Missing domain
    artifacts are a build failure: there is deliberately no fallback to the
    paper contribution.
    """
    prepared=a.read(Path(prepared_dir)/'paper_source.json',{})
    if not prepared.get('sha256'): raise ValueError('Seed extraction archive lacks paper source identity')
    domain_seed=a.read(Path(prepared_dir)/'domain_seed.json',{})
    domain_idea_path=Path(prepared_dir)/'domain_idea.json'
    paper_idea_path=Path(prepared_dir)/'idea.json'
    if not domain_seed.get('domain') or not domain_idea_path.is_file() or not paper_idea_path.is_file():
        raise BuildFailure('[Domain description failed] Seed archive lacks a domain-level description; construction stopped without falling back to the paper contribution.',
                           'model_failure',
                           'Repeat paper input preparation, confirm the construction model is available, and start a new run.')
    requested=str(user_domain or domain_seed.get('declared_domain') or '').strip()
    domain=str(requested or domain_seed['domain']).strip()
    source='user' if requested else str(domain_seed.get('domain_source') or 'inferred_from_paper')
    return {
        'prepared':prepared,
        'paper_idea':a.read(paper_idea_path,{}),
        'domain_seed':domain_seed,
        'build_idea_path':domain_idea_path,
        'evaluation_idea_path':paper_idea_path,
        'domain':domain,
        'domain_source':source,
    }


def _latest_manifest(output):
    manifests=list((output/'construction').rglob('space_manifest.json'))
    if not manifests: return None,{}
    latest=max(manifests,key=lambda p:p.stat().st_mtime)
    return latest,a.read(latest,{})


def _require_built_space(output):
    """Return the one published space or raise a resumable/real build stop."""
    manifests=list((output/'construction').rglob('space_manifest.json'))
    built=[p.parent/'space' for p in manifests if a.read(p,{}).get('status')=='space_built' and (p.parent/'space').is_dir()]
    if len(built)==1: return built[0]
    _,state=_latest_manifest(output)
    status=state.get('status')
    counts={k:state.get(k) for k in ('merged_candidate_count','screened_cumulative_count','pending_record_count','eligible_record_count','selected_for_build_count','final_space_paper_count')}
    if status=='screening_incomplete':
        raise BuildFailure(
            f"[Screening incomplete] Screened={counts.get('screened_cumulative_count')}, pending={counts.get('pending_record_count')}, eligible={counts.get('eligible_record_count')}. Candidates, judgments, and progress saved.",
            'screening_incomplete',
            'Choose Continue screening for the next batch under the original budget; completed judgments will not repeat model calls.',
            run_status='screening_incomplete',build_status='paused')
    if status=='screening_insufficient':
        raise BuildFailure(
            f"[Insufficient references] All candidates screened; only {counts.get('eligible_record_count')} are eligible, below the minimum. Candidates, judgments, and progress saved.",
            'insufficient_candidates',
            'Expand years or retrieval sources, or add manual references before rescreening. Criteria will not be relaxed to fill a quota. Other module results are unaffected.',
            run_status='screening_insufficient',build_status='paused')
    if status=='taxonomy_review_required':
        raise BuildFailure(
            '[Taxonomy review required] Both trees archived, but semantic quality has not passed the freeze threshold. Status and quality reports retained; no frozen landscape published.',
            'taxonomy_review_required',
            'Inspect reports/taxonomy_build_report.json; choose Review taxonomy and continue or Resume construction from checkpoint.',
            run_status='taxonomy_review_required',build_status='review_required')
    if status in {'taxonomy_paused','taxonomy_classification_unavailable','taxonomy_audit_unavailable','taxonomy_reconciliation_unavailable','taxonomy_reconciliation_output_invalid'}:
        raise BuildFailure(
            f'[Taxonomy construction paused] Current status: {status}; paper processing and checkpoints retained.',
            'taxonomy_resume_required',
            'Restore model service and choose Resume construction from checkpoint.',
            run_status='taxonomy_paused',build_status='paused')
    if status=='screening_scope_review_required':
        raise BuildFailure(
            f"[Scope review] Eligible={counts.get('eligible_record_count')}, at or above the suggested maximum. Full list retained without truncation.",
            'scope_review_required',
            'Review scope_card.json and reports/screening_report.json for domain breadth, acceptance rate, and representative papers; then choose Continue with full list.',
            run_status='screening_scope_review_required',build_status='review_required')
    raise ValueError('Construction did not publish exactly one space_built frozen landscape; inspect logs and the manifest')


def freeze_space(run,source):
    out=r.run_dir(run)/'output'; snapshot=out/'space_snapshot'
    if snapshot.exists(): raise ValueError('Frozen landscape snapshot already exists; overwriting is forbidden')
    for name in ('problem_taxonomy.json','solution_taxonomy.json','contribution_edges.json'):
        if not (source/name).is_file(): raise ValueError('Frozen landscape is missing '+name)
    shutil.copytree(source,snapshot)
    text=execute(run,[module_entry('novelty-eva'),'validate-space','--space-dir',str(snapshot)],'Validating frozen landscape')
    # CLI exits nonzero on invalid trees; additionally require its explicit valid:true publication.
    start=text.find('{'); integrity=json.loads(text[start:])
    if integrity.get('valid') is not True: raise ValueError('Landscape validation failed')
    hashes={p.relative_to(snapshot).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(snapshot.rglob('*')) if p.is_file()}
    identity={'source':str(source),'sha256':hashlib.sha256(json.dumps(hashes,sort_keys=True).encode()).hexdigest(),'files':hashes,'integrity':integrity}
    r.save_json(out/'space_identity.json',identity); r.update(run['id'],build_status='completed')
    r.event(run['id'],'Landscape construction/validation completed; this run remains reusable even if assessment fails')
    return snapshot

def build_command(settings,literature_config,idea_path,construction_dir,seed_identity_path=None,domain=None):
    """The exact auto-research command for one build; values come from the run's
    frozen literature configuration, never from ambient environment state.

    ``idea_path`` is the field-level construction description.  The research
    domain is always passed explicitly: the user's value wins, otherwise the
    field name inferred alongside that description is used.
    """
    command=[module_entry('novelty-eva'),'auto-research','--idea',str(idea_path),'--runs-dir',str(construction_dir),'--no-evaluate',
             '--min-space-papers',str(settings['min_papers']),'--max-space-papers',str(settings['max_papers']),'--max-candidates',str(settings['max_candidates'])]
    command+=['--start-year',str(literature_config['start_year']),'--end-year',str(literature_config['end_year']),'--db',*literature_config['databases']]
    if literature_config['unpaywall_email']:
        # Unpaywall requires a contact address; it reaches the real downloader
        # here, not just the settings page.
        command+=['--unpaywall-email',literature_config['unpaywall_email']]
    resolved_domain=str(domain if domain is not None else settings.get('domain') or '').strip()
    if resolved_domain:
        command+=['--domain',resolved_domain]
    if seed_identity_path:
        # A target paper used as a retrieval seed must be excluded from the reference landscape by identity; archive exclusions.
        command+=['--exclude-seed-paper',str(seed_identity_path)]
    return command


def workflow(run):
    directory=r.run_dir(run); output=directory/'output'; payload=json.loads(run['config']); settings=payload['settings']; inputs=payload['inputs']; materials=s.task_dir(run['task_id'])/'materials'
    def path(role): return str(s.inside(materials,inputs[role]))
    # Recheck saved paths inside the worker, after the API's check and before any CLI launch.
    paths=r.validate_paths(materials,inputs)
    module=run['module']
    # Resolve the saved credential references into the values this run needs.
    # Only this process sees the key, and only for the child it launches.
    resolved=model_config.resolve(module,settings)
    reserved_models=json.loads(run.get('queue_models') or '[]')
    if reserved_models and r.queue_models(resolved)!=reserved_models:
        raise ValueError('Resolved model changed while queued; restart the run to assign the correct model queue')
    if not resolved['configured']: raise ValueError('；'.join(resolved['missing']))
    r.save_json(directory/'model_snapshot.json',model_config.snapshot(module,resolved,captured=s.now()))
    if module=='fidelity':
        s.validate_inputs(materials,paths)
        command=[module_entry('fidelity-eva'),'--paper',path('paper'),'--code-root',path('code_root'),'--output',str(output)]
        command.extend(model_config.fidelity_cli_options(settings,resolved))
        if payload.get('checkpoint_run'):
            previous = r.get(payload['checkpoint_run'],run['task_id'])
            archived = r.run_dir(previous)/'output'
            if (archived/'.llm-cache').is_dir():
                shutil.copytree(archived/'.llm-cache',output/'.llm-cache')
                command.append('--clear-failed-cache')
            # Rebuild task state from cached successful responses so partial terminal
            # checkpoints cannot cause a failed extraction or review to be skipped.
            if (archived/'result_manifest.json').is_file():
                prior_raw,_ = s.committed(archived)
                errors = [str(task.get('error') or '') for task in prior_raw.get('run_metadata',{}).get('task_usage',[])]
                if any('shared follow-up input-token budget exhausted' in error for error in errors):
                    command.extend(['--retrieval-input-tokens','480000','--followup-input-tokens','3000000','--commitment-batch-max-commitments','1'])
                if any('status=413' in error or 'HTTP 413' in error or 'Function source windows exceed' in error
                       or 'empty response body' in error for error in errors):
                    command.extend(['--commitment-batch-input-tokens','18000',
                                    '--commitment-batch-max-commitments','1'])
                elif any("response content preview: ''" in error for error in errors):
                    command.extend(['--commitment-batch-max-commitments','1'])
                elif any(t.get('reason_code') == 'complete_source_requires_split'
                       for t in prior_raw.get('stage_tasks', [])):
                    command.extend(['--commitment-batch-input-tokens','80000',
                                    '--commitment-batch-max-commitments','1'])
        execute(run,command,'Code Fidelity assessment',model_config.child_environment('fidelity',settings,resolved))
        raw,_=s.committed(output); projected=s.projection(raw)
        issues=projected['execution'].get('run_complete') is False or any(b.get('review_required') for b in projected['blocks'])
        return projected,'completed_with_issues' if issues else 'completed'
    if module=='effectiveness':
        mode=run['mode']; command=[sys.executable,'-m','effectiveness_eva.cli','--output',str(output)]
        if mode=='paper':
            command+=['--paper',path('paper')]
            if payload.get('checkpoint_run'):
                previous=r.get(payload['checkpoint_run'],run['task_id'])
                archived=r.run_dir(previous)/'output'
                for name in ('stage_checkpoints.json','paper_source.json','idea.json','plan.json','author_experiments.json'):
                    if (archived/name).is_file():
                        shutil.copy2(archived/name,output/name)
                command.append('--resume')
                r.event(run['id'],'Checking stage checkpoints from previous effectiveness run: '+previous['id'])
        else:
            command+=['--proposal',path('proposal')]
            if mode=='plan': command+=['--plan-only']
            else:
                if settings.get('execution_confirmed') is not True: raise ValueError('Script execution has not been confirmed')
                execution.require()
                command+=['--code-root',path('code_root'),'--workspace-root',str(directory/'output'/'workspace'),'--sandbox-type','subprocess']
        command.extend(model_config.effectiveness_cli_options(settings,resolved))
        execute(run,command,'Paper validation requirement assessment' if mode=='paper' else 'Evaluation plan generation' if mode=='plan' else 'Validation script workflow',
                model_config.child_environment('effectiveness',settings,resolved))
        projected=a.effectiveness(output,mode)
        status='planned' if mode=='plan' else 'completed_with_issues' if mode=='execute' and (not projected['measured_results'] or projected['health'].get('failed_runs')) else 'completed'
        return projected,status
    mode=run['mode']
    # Validate the model profile for this exact novelty mode before any CLI call.
    model_env=model_config.child_environment('novelty',settings,resolved)
    removals=model_config.child_env_removals('novelty',settings)
    r.update(run['id'],build_status='running')
    literature_config=None
    resume_request=a.read(directory/'control'/'resume.json',{})
    if resume_request:
        r.save_json(directory/'control'/'resume_used.json',{**resume_request,'consumed_at':s.now()})
        (directory/'control'/'resume.json').unlink(missing_ok=True)
        r.event(run['id'],f"Continuing from original construction directory: {resume_request.get('action')}")
    if mode=='build' and not resume_request:
        from . import literature
        literature_config=literature.resolve()
        # Freeze the non-sensitive literature facts for exactly this run; later
        # configuration edits must not touch this snapshot or the running build.
        r.save_json(directory/'literature_snapshot.json',literature.snapshot(literature_config,captured=s.now()))
        problems=literature.errors(literature_config)
        if problems: raise ValueError('；'.join(problems))
        r.update(run['id'],stage='Literature retrieval preflight')
        r.event(run['id'],'Checking selected retrieval services without LLM calls or full-text count verification')
        report=literature.check(literature_config)
        r.save_json(directory/'literature_preflight.json',report)
        for item in report['results']:
            r.event(run['id'],f"Literature service {item['label']}: {item['status']} | {item['detail']}")
        if report.get('partial'):
            r.event(run['id'],'Some retrieval sources are unavailable; candidate coverage may be limited. Failed sources remain selected.')
        if not report['available']:
            raise BuildFailure('[Retrieval unavailable] All selected services failed preflight; stopped before any LLM call.',
                               'retrieval_unavailable',
                               'Inspect each source under Model connections > Literature services. Check keys for authentication failures, retry later or add dedicated keys for rate limits, '
                               'and check backend connectivity for network errors before starting a new run.')
        if report.get('unpaywall',{}).get('enabled'):
            r.event(run['id'],'Unpaywall contact email passed to the downloader; open-access queries run per paper and were not separately checked in preflight.')
        else:
            r.event(run['id'],'No Unpaywall contact email; this build skips Unpaywall queries, which may reduce open-access discovery.')
        for name,value in literature.child_environment(literature_config).items():
            if value: model_env[name]=value
            else: removals.append(name)
    input_kind=settings.get('input','paper')
    idea_source=settings.get('idea_source','manual') if mode=='build' else 'manual'
    seed_from_paper=mode=='build' and idea_source=='paper'
    manual_idea={'idea_id':'input_'+run['id'],**{k:v for k,v in settings.get('idea',{}).items() if k in {'title','problem_text','solution_text'}}}
    build_idea_path=directory/'idea.json'
    evaluation_idea_path=build_idea_path
    seed_info=None; reuse_seed=False; paper_idea=None; domain_seed=None
    resolved_domain=str(settings.get('domain') or '').strip()
    domain_source='user' if resolved_domain else ''
    if seed_from_paper:
        # New construction from a shared paper PDF produces two independent inputs:
        # 1) idea.json: the paper contribution, reserved for assessment after construction;
        # 2) domain_idea.json: the domain-level description for retrieval, scope cards, and screening.
        # Stop on domain-description failure; never fall back to the paper contribution.
        prepared_dir=output/'seed_input'
        if resume_request:
            # Resume reuses both archived inputs without parsing or generating the domain again.
            seed_inputs=resolve_seed_inputs(prepared_dir,user_domain=resolved_domain)
        else:
            prepare_command=[module_entry('novelty-eva'),'prepare-paper-input','--paper',path('paper'),'--output-dir',str(prepared_dir)]
            if str(settings.get('domain') or '').strip():
                # Pass the user domain before generation, rather than only overriding --domain later.
                prepare_command+=['--domain',str(settings['domain']).strip()]
            try:
                execute(run,prepare_command,
                        'Paper parsing, contribution extraction, and domain description',model_env,removals)
            except RuntimeError as exc:
                detail=str(exc)
                failure=a.read(prepared_dir/'domain_seed_failure.json',{})
                if failure.get('stage')=='domain_scope_description' or 'domain_scope_description' in detail:
                    if failure.get('error'): detail=str(failure['error'])
                    raise BuildFailure('[Domain description failed] Construction stopped without falling back to the paper contribution: '+detail.split(';',1)[-1][:900],
                                       'model_failure',
                                       'The construction model generates the domain description from the paper. Check novelty connection/model settings and logs, then start a new run.') from exc
                raise BuildFailure('[Model request or output failed] Seed idea extraction failed; construction stopped: '+detail.split(';',1)[-1][:900],
                                   'model_failure',
                                   'Seed extraction uses construction/reasoning models. Check novelty connection/model settings and logs, then start a new run.') from exc
            seed_inputs=resolve_seed_inputs(prepared_dir,user_domain=resolved_domain)
        prepared=seed_inputs['prepared']
        paper_idea=seed_inputs['paper_idea']
        domain_seed=seed_inputs['domain_seed']
        build_idea_path=seed_inputs['build_idea_path']
        evaluation_idea_path=seed_inputs['evaluation_idea_path']
        resolved_domain=seed_inputs['domain']
        domain_source=seed_inputs['domain_source']
        seed_info={'paper':inputs.get('paper',''),'title':prepared.get('title',''),'paper_id':prepared.get('paper_id',''),
                   'sha256':prepared.get('sha256'),'prepared_dir':'output/seed_input',
                   'paper_contribution_file':'output/seed_input/idea.json',
                   'domain_seed_file':'output/seed_input/domain_seed.json',
                   'domain_seed':{'domain':domain_seed.get('domain'),'idea':domain_seed.get('idea'),
                                  'source':domain_seed.get('source'),'generator_contract':domain_seed.get('generator_contract')},
                   'identity_basis':'Paper file SHA-256 and title',
                   'exclusion_rule':'Enabled: exclude the seed paper by normalized title/DOI identity, not topic similarity',
                   'exclusion_result':'See candidate_pool/seed_paper_exclusions_*.json. Zero matches means no identifiable seed record was found, not confirmed absence of the target paper.'}
        # When the same paper is both seed and assessment target, reuse its first extraction to avoid inconsistent main contributions.
        reuse_seed=input_kind=='paper' and hashlib.sha256(Path(path('paper')).read_bytes()).hexdigest()==prepared.get('sha256')
    elif mode=='build' or input_kind=='idea':
        from novelty_eva.schemas.evaluation import IdeaInput
        r.save_json(build_idea_path,IdeaInput.model_validate(manual_idea).model_dump(mode='json'))
    if not resume_request:
        r.save_json(directory/'space_sources.json',{
        'idea_source':idea_source if mode=='build' else '',
        'construction':{'idea_source':idea_source,
                        'idea':a.read(build_idea_path,{}) if mode=='build' else {},
                        'paper_contribution':paper_idea,
                        'domain_seed':domain_seed,
                        'build_input':'domain_seed' if seed_from_paper else 'manual_idea',
                        'domain':resolved_domain,
                        'domain_source':domain_source or 'pending',
                        'seed_paper':seed_info} if mode=='build' else None,
        'evaluation':{'input':input_kind,
                      'paper':inputs.get('paper','') if input_kind=='paper' else '',
                      'idea':a.read(evaluation_idea_path,{}) if input_kind=='idea' else None,
                      'reused_seed_extraction':reuse_seed},
        'reuse_run_id':settings.get('reuse_run_id',''),
        'space_path':settings.get('space_path','')})
    if mode=='build' and resume_request:
        latest,state=_latest_manifest(output)
        collection=latest.parent if latest else None
        if collection is None: raise ValueError('Original construction directory missing; cannot continue')
        action=str(resume_request.get('action') or '')
        collection_arg=str(collection)
        if action=='continue_screening':
            execute(run,[module_entry('novelty-eva'),'screen-space','--collection-dir',collection_arg,'--continue'],
                    'Continue screening: next batch under original budget',model_env,removals)
        elif action=='accept_over_limit':
            execute(run,[module_entry('novelty-eva'),'build-space','--collection-dir',collection_arg,'--accept-over-limit'],
                    'Scope review passed: construct from confirmed list',model_env,removals)
        elif action=='retry_review_tree':
            execute(run,[module_entry('novelty-eva'),'build-space','--collection-dir',collection_arg,'--retry-review-tree','both'],
                    'Continue construction after taxonomy review',model_env,removals)
        elif action=='resume_taxonomy':
            execute(run,[module_entry('novelty-eva'),'build-space','--collection-dir',collection_arg,'--resume'],
                    'Resume construction from taxonomy checkpoint',model_env,removals)
        elif action!='finalize_space':
            raise ValueError('Unsupported continuation action: '+action)
        _,state=_latest_manifest(output)
        if state.get('status')=='screening_completed':
            # Once the last batch passes construction requirements, finish construction in the same resumed run.
            execute(run,[module_entry('novelty-eva'),'build-space','--collection-dir',collection_arg],
                    'Screening completed; constructing dual-tree landscape',model_env,removals)
        source=_require_built_space(output)
    if mode=='build' and not resume_request:
        command=build_command(settings,literature_config,build_idea_path,output/'construction',
                              output/'seed_input'/'seed_identity.json' if seed_from_paper else None,
                              domain=resolved_domain or None)
        try:
            execute(run,command,'Domain identification, literature retrieval, and dual-tree construction',model_env,removals)
        except RuntimeError as exc:
            raise classify_build_failure(exc) from exc
        finally:
            # Preserve the resolved field even when later retrieval or construction fails.
            resolutions=list((output/'construction').rglob('domain_resolution.json'))
            if len(resolutions)==1:
                resolution=a.read(resolutions[0],{})
                sources=a.read(directory/'space_sources.json',{})
                if resolution.get('domain') and sources.get('construction'):
                    # A paper-derived domain passed explicitly remains paper-derived;
                    # --domain alone does not make it user-specified.
                    previous_source=sources['construction'].get('domain_source')
                    sources['construction'].update(domain=resolution['domain'])
                    if previous_source not in {'inferred_from_paper','user'}:
                        sources['construction']['domain_source']=resolution['source']
                    r.save_json(directory/'space_sources.json',sources)
        source=_require_built_space(output)
    if mode=='reuse' and settings.get('reuse_run_id'):
        old=r.get(settings['reuse_run_id'],run['task_id']); source=r.run_dir(old)/'output'/'space_snapshot'
        # Verify the previously frozen files before copying them.
        identity=a.read(r.run_dir(old)/'output'/'space_identity.json',{})
        if not identity.get('files'): raise ValueError('Selected landscape lacks a frozen identity')
        for name,digest in identity['files'].items():
            if hashlib.sha256(s.inside(source,name).read_bytes()).hexdigest()!=digest: raise ValueError('Selected frozen landscape content changed')
    elif mode=='reuse': source=s.inside(materials,settings['space_path'])
    snapshot=freeze_space(run,source)
    r.update(run['id'],evaluation_status='running')
    evaluation=output/'evaluation'
    command=[module_entry('novelty-eva'),'evaluate-space','--space-dir',str(snapshot),'--output-dir',str(evaluation)]
    if input_kind=='idea': command+=['--idea',str(evaluation_idea_path)]
    elif reuse_seed: command+=['--prepared-input',str(output/'seed_input')]
    else: command+=['--paper',path('paper')]
    try:
        execute(run,command,'Novelty assessment against frozen landscape',model_env,removals)
    except RuntimeError as exc:
        raise classify_build_failure(exc,phase='evaluate') from exc
    projected=a.novelty(output); r.update(run['id'],evaluation_status='completed')
    return projected,'completed'

def main(rid):
    s.init(); r.init()
    # Register before waiting: queued supervisors make no model/CLI calls.
    worker_pid=os.getpid(); worker_birth=psutil.Process().create_time()
    with s.connect() as db:
        registered=db.execute("""UPDATE module_runs SET worker_pid=?,worker_birth=?,updated=?
            WHERE id=? AND status='queued' AND worker_pid IS NULL""",
            (worker_pid,worker_birth,s.now(),rid)).rowcount
    if not registered: return
    next_reconcile=0.0
    while True:
        queued=r.get(rid)
        if queued['status']!='queued' or queued['worker_pid']!=worker_pid:
            return
        if r.claim_serial_slot(rid,worker_pid,worker_birth): break
        if time.monotonic()>=next_reconcile:
            r.reconcile()
            next_reconcile=time.monotonic()+5
        time.sleep(.5)
    r.event(rid,'Required models are available; starting this module')
    run=r.get(rid); directory=r.run_dir(run); output=directory/'output'; result=None
    try:
        result,status=workflow(run); r.save_json(directory/'projection.json',result)
        r.save_json(directory/'artifacts.json',a.index_artifacts(directory))
        r.update(rid,status=status,stage='Plan generated' if status=='planned' else 'Original results published'); r.event(rid,'Exit status and required artifacts validated; results belong to this run')
    except Exception as exc:
        fresh=r.get(rid); message=f'Stage {fresh["stage"]}: {exc}'
        resumable=isinstance(exc,BuildFailure) and bool(exc.run_status)
        # Keep actual partial work readable.  A resumable stop has no frozen
        # space and no evaluation, so it must not publish a novelty conclusion.
        try:
            if not resumable:
                if run['module']=='effectiveness': result=a.effectiveness(output,run['mode'],strict=False)
                elif run['module']=='novelty': result=a.novelty(output,strict=False)
                if result: r.save_json(directory/'projection.json',result)
        except Exception: pass
        r.save_json(directory/'artifacts.json',a.index_artifacts(directory))
        extra={}
        if run['module']=='novelty':
            if resumable:
                extra['build_status']=exc.build_status or 'paused'
            else:
                if fresh['build_status']=='running': extra['build_status']='failed'
                if fresh['evaluation_status']=='running': extra['evaluation_status']='failed'
        if isinstance(exc,BuildFailure):
            extra['error_category']=exc.category
            extra['error_advice']=exc.advice
        if run['module']=='effectiveness':
            state=a.read(output/'state.json',{})
            if state.get('active_stage'): extra['stage']=state['active_stage']
            if state.get('error'): message=f'Stage {state.get("active_stage")}: {state["error"]}'
        if resumable:
            # Underlying manifests support resume; preserve the actual paused status rather than replacing it with failed.
            stage_label={'screening_incomplete':'Round completed; awaiting continuation','screening_insufficient':'Insufficient reference literature',
                         'screening_scope_review_required':'Waiting for scope review','taxonomy_review_required':'Taxonomy review needed',
                         'taxonomy_paused':'Taxonomy construction paused'}.get(exc.run_status,exc.category)
            r.update(rid,status=exc.run_status,stage=stage_label,error=message,**extra)
            r.event(rid,message)
        else:
            r.update(rid,status='failed',error=message,**extra); r.event(rid,message)
        with (directory/'logs'/'worker.log').open('a',encoding='utf-8') as log: log.write(message+'\n')

if __name__=='__main__': main(sys.argv[1])
