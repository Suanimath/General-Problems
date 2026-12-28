"""Polish the *actual* catalogue selection by SQP and its exposure floor.
Export the resulting legal optical chart only, never an interpolated spectrum.
"""
from x4T import *
from x4wave import optical
from model import save,load
import contextlib,io

def mount(src,dst,level='quick',floor='0.647',guard='1.0',ngrey='1'):
    assert dst.startswith('x4')
    z,I=load(src)
    assert (I==grey).sum()==int(ngrey)
    factor=float(guard);gridstep=.125 if level in ('full','final')else .5
    job,_=bright(src,fix=[True]*8,gridstep=gridstep,floor=float(floor),guard=factor)
    job.zero=int(np.argmax(abs(z[:16])))
    y=np.r_[z,E0,F0]
    plan=dict(pilot=[(4,5,18,0)],quick=[(4,5,18,0),(5,6,24,0)],
              full=[(5,6,34,0),(6,8,26,256),(8,10,26,256)],
              final=[(7,9,22,256),(9,11,22,256),(10,12,20,256)])[level]
    begin=time.monotonic();trace=[]
    for n,m,cycles,disk in plan:
        with contextlib.redirect_stdout(io.StringIO()):
            y=solve(job,y,n,m,cycles,disk,True,lm=2.e-6,marker=trace)
    r,g,M=state(job,y,n,m,disk)
    active=np.flatnonzero(g.v<1.e-6)
    cols=np.delete(np.arange(33),job.zero)
    A=g.j[active][:,cols]
    C=np.linalg.norm(A,axis=1)
    grad=.25*r.v@r.j[:,cols]
    nu,res=nnls((A/C[:,None]).T,grad,maxiter=400);nu/=C
    labels_all=labels(job)+[f'T_{f}_{w}'for f in job.fields for w in ['F','d','C']]
    assert len(labels_all)==len(g.v)
    note=dict(value=val(r),slack=float(min(g.v)),raw_norm=np.linalg.norm(grad),residual=res,
              multipliers={labels_all[i]:v for i,v in zip(active,nu)},exposure=job.T.v.tolist())
    nominal=optical(y[:33],I,job.slot,*y[33:35])
    resolution=256 if level!='pilot'else 128
    actual=mtf(nominal,resolution)
    save(dst,y[:33],I,job.slot,*y[33:35],predicted=val(r),margin=note['slack'],gap=.0003*factor)
    note.update(src=src,steps=plan,requested=level,elapsed=time.monotonic()-begin,mtf=actual,source_ids=[names[k]for k in I],
         resolution=resolution,estimate=actual['score'][0],T_min=float(np.min(actual['absorption_only_transmission'])),solver=trace,
         exposure_threshold=job.floor,safety=factor)
    Path('runs/'+dst+'_wave.json').write_text(json.dumps(note,indent=1)+'\n')
    print(src,dst,level,note['estimate'],note['T_min'],note['slack'],round(note['elapsed'],3),flush=True)
if __name__=='__main__':
    level,prefix,floor=sys.argv[1:4]
    for src in sys.argv[4:]:
        dst=prefix+src.removeprefix('x4')
        if Path('runs/'+dst+'_wave.json').exists():continue
        try:mount(src,dst,level,floor)
        except (ValueError,ArithmeticError,FileNotFoundError)as exc:print('error',src,str(exc)[:72],flush=True)

