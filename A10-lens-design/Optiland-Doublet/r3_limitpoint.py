"""A deterministic test of the active f constraint, separate from the paired search.

No radius or sensor scan. Keep the geometry variables at the original
stationary point and replace f by 101 minus exactly 256 binary64 units.
The last curvature and d-line back focus follow from paraxial optics.
"""
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
from r3_glass import G,load,read,exact,report,np
import json,math,sys

ANCHOR='r3focus'
TARGET='r3limit'
F0=101.-256.*math.ulp(101.)


def point():
    z,i,s=load(ANCHOR)
    assert s==10 and F(101)-F(F0)==F(1,2**38)
    z[8]=F0-100.
    return z,i,s


def lens():
    from r3_outcome import certify
    z,i,s=point()
    p=Path('models/'+TARGET+'.optiland.json')
    assert not p.exists()
    row=certify(TARGET,z,i,s,F0)
    assert row['eligible']and abs(row['EFL']-F0)<5.e-13
    f=exact(report(TARGET))[-1]
    assert F(0)<101-f<F(1,2**37)
    summary=dict(used=ANCHOR,test=row,target=F0,reference=report(ANCHOR)['score'],
           real_focal_gap=str(101-f),file=sha256(p.read_bytes()).hexdigest())
    Path('runs/r3limit_locked.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
    print('design',F0,row['EFL'],row['score'],row['independent'],float(101-f))


def proof():
    import r3_cert as cert
    import r2_path as iv
    from r3_oct_check import Chart,ld,LD
    z,i,s=point()
    u,j,r=load(TARGET)
    assert np.array_equal(z,u) and np.array_equal(i,j) and s==r
    data=read('runs/r3limit_locked.json')
    assert data['file']==sha256(Path('models/r3limit.optiland.json').read_bytes()).hexdigest()
    cert.run(TARGET)
    iv.REAL=np.float64;iv.sine_cosine.cache_clear()
    tag=[ANCHOR,TARGET]
    before,after=[read('runs/'+k+'_cert.json')for k in tag]
    for a in (before,after):
        assert a['reference']=='r2edge'and a['reference_chart']=='runs/r2_certexact.json'
        assert a['gradient_f_enclosure'][1]<0 and a['shape_lambda_lower']>0
    assert before['candidate']==ANCHOR and after['candidate']==TARGET
    low=F(before['lower_remaining_gain'])-F(after['upper_remaining_gain'])
    high=F(before['upper_remaining_gain'])-F(after['lower_remaining_gain'])
    assert 0<low<=high
    chart=Chart()
    vals=[chart.run(G[i],list(map(ld,exact(report(k))))) for k in tag]
    difference=vals[0]-vals[1]
    assert np.finfo(LD).nmant>=63 and ld(low)<difference<ld(high)
    lower=float(np.nextafter(float(low),-math.inf));upper=float(np.nextafter(float(high),math.inf))
    assert F(lower)<=low and F(upper)>=high
    a,b=[report(k)for k in tag]
    records=dict(keys=tag,efl=F0,ulp_margin=256,
        lock_delta=a['score']-b['score'],independent_delta=read('runs/independent_r3focus.json')['independent_score']-data['test']['independent'],
        real_gain_interval=[lower,upper],long_double=list(map(str,vals)),long_double_gain=str(difference),
        residual_upper=after['upper_remaining_gain'])
    Path('runs/r3limit_analysis.json').write_text(json.dumps(records,indent=2,allow_nan=False)+'\n')
    print(records)


def device():
    from r3_dense import evaluate
    from gpu import cp
    from duty import pace
    z,i,s=point()
    pairs=np.stack((i,i))
    v=np.stack((load(ANCHOR)[0],z))
    pace(cp)
    u=evaluate(cp.asarray(v),pairs)
    assert np.isfinite(u).all()and np.max(u[:,:17])<=0.
    scores=u[:,17]*2500./3.
    locked=np.array([report(name)['score']for name in (ANCHOR,TARGET)])
    assert np.max(abs(scores-locked))<1.e-10
    meta=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),native=scores.tolist(),
                constraints=u[:,:17].tolist(),locked=locked.tolist(),gain=float(scores[0]-scores[1]))
    Path('runs/r3limit_gpu.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n')
    print(scores,meta['gain'])


if __name__=='__main__':dict(lens=lens,proof=proof,device=device)[sys.argv[1]]()

