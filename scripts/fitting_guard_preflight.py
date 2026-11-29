"""Exercise the actual trainer step type and diagnostic serialization before data."""
import json,os,tempfile,time
from pathlib import Path
import numpy as np
from unrealityview.runtime import fitting_guard as guard


def main():
    with tempfile.TemporaryDirectory() as directory:
        receipt=Path(directory)/'speed.json'
        previous={k:os.environ.get(k) for k in ('UNREALITY_MAX_FIT_STEP_SECONDS','UNREALITY_FIT_SPEED_FILE')}
        try:
            os.environ['UNREALITY_MAX_FIT_STEP_SECONDS']='.25';os.environ['UNREALITY_FIT_SPEED_FILE']=str(receipt)
            # Synthetic timings exercise diagnostic plumbing, not GPU performance.
            for seconds,expected in ((.1,True),(.8,False)):
                moment=time.monotonic();guard._samples.clear()
                guard._samples.update({i:moment-(1000-i)*seconds for i in range(100,1000,100)})
                try:guard.check_fitting_speed(np.int64(1000))
                except RuntimeError as error:
                    if expected or 'FIT_SPEED_REJECTED' not in str(error):raise
                r=json.loads(receipt.read_text())
                if r['step']!=1000 or r['passed']!=expected:raise ValueError('Fitting guard serialization/decision mismatch')
        finally:
            guard._samples.clear()
            for key,value in previous.items():
                if value is None:os.environ.pop(key,None)
                else:os.environ[key]=value
    record=dict(status='FITTING_GUARD_PREFLIGHT_OK',step_type='numpy.int64',checks=['passing_window','rejected_window','json_serialization'],synthetic_timings_not_gpu_benchmark=True)
    Path('.cache').mkdir(exist_ok=True);Path('.cache/fitting_guard_preflight.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record),flush=True)


if __name__=='__main__':main()
