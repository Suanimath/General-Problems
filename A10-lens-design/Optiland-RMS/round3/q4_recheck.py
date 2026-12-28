"""Compare independent regenerated numeric arrays, excluding only provenance labels."""
import sys,json
from pathlib import Path
import numpy as np
def run(tag='q4Checked'):
    pairs={'Anchor':'q4loc11','Schur':'q4pv3','Follow':'q4follow3','Third':'q4cubic2',
           'Fourth':'q4curv','Trust':'q4trust4','Spectral':'q4specA','Blocks':'q4superA'}
    stats={}
    for suffix,source in pairs.items():
        with np.load('models/'+source+'.npz')as a,np.load('models/'+tag+suffix+'.npz')as b:
            assert set(a.files)==set(b.files)
            n=0;delta=0.
            for key in sorted(a.files):
                u,v=a[key],b[key]
                if u.dtype.kind in 'SU':
                    assert key in ('source','anchor')
                    continue
                assert u.shape==v.shape
                n+=u.size
                if u.dtype.kind=='f':
                    delta=max(delta,float(np.max(abs(u-v),initial=0.)))
                    assert np.allclose(u,v,rtol=1.e-10,atol=1.e-10)
                else:assert np.array_equal(u,v)
            stats[suffix]=dict(source=source,records=n,largest_difference=delta)
            print(suffix,n,delta)
    Path('runs/'+tag+'Comparison.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
