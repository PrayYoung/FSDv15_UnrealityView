"""Opt-in early throughput rejection; never changes fitting losses or schedule."""
import json,os,statistics,subprocess,time
from pathlib import Path
_samples={}


def check_fitting_speed(step):
    step=int(step) # Pinned DriveStudio iterates np.arange, yielding np.int64.
    limit=os.environ.get('UNREALITY_MAX_FIT_STEP_SECONDS')
    if not limit or step%100:return
    moment=time.monotonic();_samples[step]=moment
    if step not in (1000,2500,5000,10000,15000):return
    intervals=[(_samples[i]-_samples[i-100])/100 for i in range(max(200,step-500),step+1,100) if i in _samples and i-100 in _samples]
    if not intervals:return
    seconds=statistics.median(intervals);threshold=float(limit)
    payload=dict(step=step,median_wall_seconds_per_update=seconds,maximum_seconds_per_update=threshold,passed=seconds<=threshold,window_intervals=len(intervals))
    try:
        telemetry=subprocess.run(['nvidia-smi','--query-gpu=name,utilization.gpu,clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu','--format=csv,noheader'],capture_output=True,text=True,timeout=5)
        payload['gpu_telemetry']=telemetry.stdout.strip()
    except (OSError,subprocess.TimeoutExpired):payload['gpu_telemetry']='unavailable'
    path=os.environ.get('UNREALITY_FIT_SPEED_FILE')
    if path:
        p=Path(path);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(payload,indent=2)+'\n');tmp.replace(p)
    if seconds>threshold:raise RuntimeError(f'FIT_SPEED_REJECTED at {step}: {seconds:.3f}s/update exceeds {threshold:.3f}; no multi-hour slow fit')
