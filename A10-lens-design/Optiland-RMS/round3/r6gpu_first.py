"""Calibrate and run a paired batch under one GPUQ CUDA context."""
from types import SimpleNamespace
from pathlib import Path
from o6host import ident
from r6gpu import pilot
from r6gpu_search import run
if __name__=='__main__':
    print('R6 retained device', ident(), flush=True)
    if not Path('runs/r6gpu_pilot.json').exists():
        pilot(SimpleNamespace(out='runs/r6gpu_pilot.json'))
    run(SimpleNamespace(pairs=16, keep=2, steps=32, polish=32, trials=3,
                        offset=0, seed=72493, stop=5, amp=.11, verify=True,
                        out='runs/r6gpu_a01.json'))
