"""Bound workload hangs without querying cloud lifecycle or streaming logs."""
import os,signal,subprocess,time
from pathlib import Path
from unrealityview.data.cache import atomic_json


def stale_progress(started,now,paths,initial_seconds=1200,idle_seconds=600):
    existing=[p.stat().st_mtime for p in map(Path,paths) if p.exists()]
    return now-max(existing)>idle_seconds if existing else now-started>initial_seconds


def run_monitored(command,env,progress,timings,receipt):
    started=time.time();process=subprocess.Popen(command,env=env,start_new_session=True)
    def stop():
        if process.poll() is not None:return
        try:os.killpg(process.pid,signal.SIGTERM)
        except ProcessLookupError:return
        try:process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=10)
    def interrupted(signum,frame):raise SystemExit(128+signum)
    old={s:signal.signal(s,interrupted) for s in (signal.SIGTERM,signal.SIGINT)}
    try:
        while True:
            try:
                code=process.wait(timeout=30)
                if code:raise subprocess.CalledProcessError(code,command)
                return
            except subprocess.TimeoutExpired:
                # Before optimizer updates, phase receipts distinguish preparation
                # progress from a hung command. Once optimizing, demand updates.
                paths=[progress] if Path(progress).exists() else [timings]
                if stale_progress(started,time.time(),paths,idle_seconds=600 if Path(progress).exists() else 1200):
                    atomic_json(Path(receipt),dict(reason='FIT_NO_PROGRESS',initial_timeout_seconds=1200,optimizer_idle_timeout_seconds=600))
                    raise RuntimeError('FIT_NO_PROGRESS: teacher command stalled; terminating workload group')
    finally:
        stop()
        for s,handler in old.items():signal.signal(s,handler)
