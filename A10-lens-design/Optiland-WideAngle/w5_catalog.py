"""Baseline and constrained pair search. Candidate generation only.
The first pass deliberately reproduces the s4 paired screen around s4ash.
Run 'device' through gpuq + the optical guard. Use 'host' for the local
sensitivity alone or 'rank' to replay the generated shortlist via the QP.
"""
import json,time,os,sys,hashlib
from pathlib import Path
import numpy as np

def anchor(ref,tag,floor,cap):
    from s4_active import gradient
    out=Path('runs/'+tag+'_price.json')
    spec=Path('models/'+tag+'.npz')
    if out.exists() and spec.exists():
        c=json.loads(out.read_bytes())
        assert c['source']==ref and c['floor']==float(floor) and c['cap']==float(cap) and c['grid']==[256,8,10]
    else:
        gradient(ref,tag,'8',str(floor),'.13',str(cap))
    c=json.loads(out.read_bytes())
    if ref=='s4ash':
        assert abs(c['score']-.002926153233)<1.e-5 and c['min_slack']>-1.e-5
        print('baseline bound via local multipliers',c['prices'],flush=True)
    return tag

def main(mode='device',ref='s4ash',prefix='w5ash',floor='.05',cap='.999954'):
    import s4_schur as orig
    t0=time.monotonic()
    if mode=='host':
        return anchor(ref,prefix+'A',floor,cap)
    if mode=='rank':
        return orig.rerank(prefix+'G',prefix+'R')
    assert mode=='device'
    import cupy as cp
    from duty import pace
    np.seterr(all='warn')
    tag=anchor(ref,prefix+'A',floor,cap)
    print('local response prepared',time.monotonic()-t0,flush=True)
    orig.pool(tag,prefix+'G')
    pace(cp)
    cp.cuda.Stream.null.synchronize()
    print('GPU memory pool MiB',cp.get_default_memory_pool().total_bytes()/2**20,flush=True)
    print('completed',time.monotonic()-t0,flush=True)
if __name__=='__main__':main(*sys.argv[1:])
