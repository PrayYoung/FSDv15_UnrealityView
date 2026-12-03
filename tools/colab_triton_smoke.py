"""One ephemeral Colab dependency check, critical JSON return, verified stop."""
import argparse,json,os,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
from unrealityview.data.cache import atomic_json


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--gpu',choices=('L4','T4'),default='L4');args=parser.parse_args();gpu=args.gpu
    repo=Path.cwd();state_path=repo/('.private/colab_triton_smoke_state.json' if gpu=='L4' else '.private/colab_triton_smoke_t4_state.json')
    if state_path.exists():raise RuntimeError('Existing test state; inspect it before allocating another session')
    session='uv-triton-smoke-'+gpu.lower()+'-'+datetime.now(timezone.utc).strftime('%m%d-%H%M%S')
    source=(repo/'scripts/demo_compile_preflight.py').read_text();worker=repo/'.private/colab_triton_smoke_job.py';worker.write_text('PREFLIGHT_SOURCE = '+repr(source)+'\n'+(repo/'scripts/colab_triton_smoke_remote.py').read_text())
    state=dict(session=session,state='allocating',backend='colab',gpu=gpu,source_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),created_at=datetime.now(timezone.utc).isoformat())
    def save():atomic_json(state_path,state)
    save();guard=None
    if sys.platform=='darwin':guard=subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    try:
        with state_path.with_suffix('.log').open('a',buffering=1) as log:
            proc=subprocess.Popen(['colab','run','--gpu',gpu,'--session',session,'--timeout','600','--env','UV_SMOKE_GPU='+gpu,str(worker)],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
            state.update(state='submitted',owner_cli_pid=proc.pid);save()
            for line in proc.stdout:
                log.write(line);print(line.rstrip(),flush=True)
                if line.startswith('TRITON_SMOKE_RESULT '):state['result']=json.loads(line.split(' ',1)[1]);save()
            state['exit_code']=proc.wait();state['state']='tested' if state.get('result',{}).get('status')=='passed' else 'failed';save()
    finally:
        # The canonical one-shot CLI stops its VM; idempotent explicit stop also
        # covers an ambiguous allocation or lost connection for this name only.
        stop=subprocess.run(['colab','stop','-s',session],text=True,capture_output=True,timeout=90)
        state['stop_exit_code']=stop.returncode;state['stop_output']=stop.stdout[-1000:]+stop.stderr[-1000:]
        sessions=subprocess.run(['colab','sessions'],text=True,capture_output=True,timeout=60)
        combined=sessions.stdout+sessions.stderr
        state['released_verified']=sessions.returncode==0 and session not in combined and (stop.returncode==0 or 'No active sessions found' in combined)
        state['sessions_after']=sessions.stdout[-1000:];save()
    print(json.dumps({k:state.get(k) for k in ('session','state','result','released_verified')},indent=2))
    if state['state']!='tested' or not state['released_verified']:raise SystemExit(1)


if __name__=='__main__':main()
