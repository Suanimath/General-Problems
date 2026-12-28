"""Fixed-budget direct wavefront polish of material pair candidates and controls."""
import os,sys,json
from pathlib import Path
import numpy as np
from envelope import fit,options
from model import save,load


def refine(src,preset,group,samples):
    out=[]
    def name(k):return group+str(k)
    screen=np.load('models/abs_'+src+'_screen.npz')
    seeds=np.load('models/abs_'+src+'_starts.npz')
    assert np.array_equal(screen['I'],seeds['I'])
    assert np.max(abs(load(src)[0]-seeds['z'][-1]))<1.e-9
    records=Path('runs/'+group+'_pair_fits.json')
    settings=[(4,5,38),(6,7,42),(8,9,36)]
    for k in samples:
        tag=name(k)
        j=-1 if k=='ref' else int(k.lstrip('s'))
        start=seeds if k.startswith('s') else screen
        save('boot_'+tag,start['z'][j],start['I'][j],int(start['slot']),float(start['efl']),float(start['fno']))
        try:
            doc=fit('boot_'+tag,tag,preset,False,settings)
            d=dict(input=k,key=tag,index=j,score=doc['estimate'],slack=doc['slack'],
              screen_score=float(screen['screen'][j]),min_bulk=doc['T_min'],passes=True)
        except (AssertionError,ArithmeticError,ValueError,np.linalg.LinAlgError) as exc:
            d=dict(input=k,key=tag,index=j,passes=False,exception=type(exc).__name__,reason=str(exc)[:120])
        out.append(d)
        records.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
        print('direct',d,flush=True)


if __name__=='__main__':
    refine(*sys.argv[1:4],sys.argv[4:])
