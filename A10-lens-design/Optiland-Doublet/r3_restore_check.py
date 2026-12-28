"""Verify the r2flint00 replay against the surviving original numeric files."""
from pathlib import Path
from hashlib import sha256
import json,numpy as np


def replay(a='r3exchange',b='r3exchange_recheck'):
    def source(f):return Path(f)
    def read(q):return json.loads((Path('runs')/(q+'.json')).read_text())
    old,new=map(read,(a,b))
    h=sha256(source('r3_exchange.py').read_bytes()).hexdigest()
    assert h==read('r3isolated_blind')['inputs']['r3_exchange.py']
    assert old['source']==new['source']=='r2flint00'
    timers={}
    for k in ('timing_screen','elapsed'):
        timers[k]=[old.pop(k),new.pop(k)]
    for i,(x,y)in enumerate(zip(old['arms'],new['arms'])):
        timers['arm'+str(i)]=[x.pop('seconds'),y.pop('seconds')]
    old.pop('provenance')
    assert old==new
    pairs={}
    for folder,s in [('runs','_scan'),('models','0'),('models','1')]:
        p,q=(Path(folder)/(tag+s+'.npz')for tag in (a,b))
        with np.load(p)as x,np.load(q)as y:
            assert x.files==y.files
            for k in x.files:
                v,w=x[k],y[k]
                assert v.dtype==w.dtype and v.shape==w.shape and v.tobytes()==w.tobytes(),(p,k)
            pairs[str(p)]=dict(hash=sha256(p.read_bytes()).hexdigest(),other=sha256(q.read_bytes()).hexdigest(),checked=list(x.files))
    def log(tag):
        lines=Path('runs/'+tag+'.log').read_text().splitlines()
        assert len(lines)==12
        return lines[:2]+lines[4:]
    assert log(a)==log(b)
    x,y=[Path('runs/r3dispersion'+k+'.json').read_bytes()for k in ('','_fresh')]
    assert x==y
    o=dict(script=h,compared=pairs,times=timers,dispersion=sha256(x).hexdigest(),
           note='Original per-arm times not available. Times in column 2 and files named recheck refer only to the new execution.')
    print('matched scan, ranked arrays, all non-timing summary fields and dispersion')
    Path('runs/r3restore.json').write_text(json.dumps(o,indent=2)+'\n')


if __name__=='__main__':replay()

