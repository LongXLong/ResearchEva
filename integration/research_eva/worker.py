"""Durable process supervisor: survives API restarts and never executes uploaded code."""
from __future__ import annotations
import json, os, re, shutil, subprocess, sys, time
import psutil
from . import storage as s, model_config
from . import module_entry

def main(tid):
    s.init()
    # Self-registration claim: record THIS process's real pid and birth atomically
    # when transitioning queued→running.  The spawner cannot know the actual
    # interpreter pid (venv launchers/trampolines fork a child), so relying on the
    # spawner-recorded pid deadlocks the claim on such environments.
    for _ in range(100):
        row=s.get_task(tid)
        if row['status']!='queued': return
        with s.connect() as db:
            claimed=db.execute("UPDATE tasks SET status='running',updated=?,worker_pid=?,worker_birth=? WHERE id=? AND status='queued'",
                               (s.now(),os.getpid(),psutil.Process().create_time(),tid)).rowcount
        if claimed: break
        time.sleep(.1)
    else: return
    directory=s.task_dir(tid); proc=None
    try:
        paper,code=s.validate_inputs(directory/'materials',json.loads(row['inputs']))
        command=[module_entry('fidelity-eva'), '--paper',str(paper),'--code-root',str(code),'--output',str(directory/'output')]
        command.extend(model_config.fidelity_cli_options())
        # Store invocation without any credential value. CLI consumes the named environment variable.
        (directory/'command.json').write_text(json.dumps(model_config.redact_command(command),ensure_ascii=False,indent=2),encoding='utf-8')
        env=os.environ.copy(); env['PYTHONIOENCODING']='utf-8'; env['PYTHONUNBUFFERED']='1'; env['PYTHONDONTWRITEBYTECODE']='1'
        # The key travels through the child environment only, under the variable
        # name the CLI was told to read; it never appears on the command line.
        extra=model_config.child_environment('fidelity',{'mode':'presence'})
        env.update(extra)
        secrets={value for name,value in env.items() if name.upper().endswith('API_KEY') and value and len(value)>4}
        proc=subprocess.Popen(command,cwd=directory,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        s.update(tid,child_pid=proc.pid,child_birth=psutil.Process(proc.pid).create_time())
        with (directory/'logs'/'run.log').open('w',encoding='utf-8') as log:
            for line in proc.stdout:
                for secret in secrets: line=line.replace(secret,'[redacted]')
                log.write(line); log.flush()
                if line.strip():
                    match=re.match(r'\[\d\d:\d\d:\d\d\]\s+(start|done|fail)\s+(\S+)',line)
                    if match: s.update(tid,stage=match.group(2))
                    s.event(tid,line.strip())
        code=proc.wait(); s.update(tid,exit_code=code)
        if code!=0: raise RuntimeError(f'fidelity-eva exited with code {code}; stage {s.get_task(tid)["stage"]}; '+last_error(directory))
        s.update(tid,stage='Validating published artifacts')
        raw,_=s.committed(directory/'output')
        projected=s.projection(raw)
        temp=directory/'result.tmp'; temp.write_text(json.dumps(projected,ensure_ascii=False,indent=2),encoding='utf-8'); os.replace(temp,directory/'result.json')
        issues=projected['execution'].get('run_complete') is False or any(b.get('review_required') is True for b in projected['blocks'])
        s.update(tid,status='completed_with_issues' if issues else 'completed',stage='Fidelity results published (review required)' if issues else 'Fidelity results published')
        s.event(tid,'Fidelity process exited successfully; manifest, hashes, and required artifacts validated. Novelty and effectiveness were not run')
    except Exception as exc:
        if proc and proc.poll() is None: proc.kill(); proc.wait()
        message=f'Stage {s.get_task(tid)["stage"]}: {exc}'
        s.update(tid,status='failed',error=message); s.event(tid,message)
        with (directory/'logs'/'worker.log').open('a',encoding='utf-8') as log: log.write(message+'\n')

def last_error(directory):
    lines=(directory/'logs'/'run.log').read_text(encoding='utf-8',errors='replace').splitlines()
    errors=[line for line in lines if 'error:' in line.lower() or 'Error' in line]
    return '\n'.join((errors or lines)[-4:])[-1600:]

if __name__=='__main__': main(sys.argv[1])
