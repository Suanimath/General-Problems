"""Independent traces of the predicted steps, without any refitting."""
from optical import save, load, get, mtf, physical
from precheck import precheck
import sys, json
from pathlib import Path
import numpy as np


def trial(key, n, combined=True):
    d = json.loads(Path(f'runs/{key}_descent_{n}.json').read_text())
    p = json.loads(Path(f'models/{key}.json').read_text())
    z,idx=load(key)
    slot,E,F=p['slot'],p['efl'],p['fno']
    rows=[]
    for scale,det in [(0,0),(1,0),(0,1),(1,1)]:
        if scale and det and not combined:break
        e=E*(1+scale*d['scale']['step'])
        shift=det*d['sensor_mm']['step']
        base=physical(z,idx,slot,e,F)
        z1=z.copy()
        z1[32]+=shift/(.05*base[34])
        tag=f'trial_{key}_{n}_{scale}{det}'
        save(tag,z1,idx,slot,e,F)
        args=get(tag)
        check=precheck(args,angles=np.arange(241)*.125,nr=112)
        res=mtf(args,N=n)
        val=res['score'][0]
        gain=d['score']-val
        if not (scale+det):assert abs(gain)<5.e-12
        if scale+det==1:
            guaranteed=d['scale' if scale else 'sensor_mm']['lower_gain']
            assert gain+5.e-12>=guaranteed,(gain,guaranteed)
        assert check['air']>0. and check['max_d']<.02 and check['minL']>0. and check['edge']>1 and check['center']>2 and check['ttl']<80 and check['bfd']>12
        rows.append(dict(tag=tag,score=val,gain=gain,both=bool(scale and det),efl=e,move_mm=shift,check=check))
        print(tag,val,gain,flush=True)
        if not scale and not det:Path('models/'+tag+'.json').unlink()
    Path(f'runs/{key}_trial_{n}.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    for name in sys.argv[2:]:
        trial(name,int(sys.argv[1]))
