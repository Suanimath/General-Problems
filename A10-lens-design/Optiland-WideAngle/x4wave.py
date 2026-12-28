"""Refine precomputed paths on a common full-colour phase objective."""
from x4track import *
from precheck import precheck
from optical import pixels
import contextlib,io

def scheme(key):
    return dict(quick=[(4,5,31),(6,7,28)],full=[(5,6,54),(7,8,40),(8,10,32)],
      final=[(8,10,38),(10,12,23)],pilot=[(4,5,31)])[key]
def optical(z,I,slot,e,f):
    s,j,R=prescription(z,I,slot,e,f,False)
    assert all(names[k]in attenuation for k in I)
    s[np.flatnonzero(s[:,3]!=1.),5:]=alpha[I]
    return s,j,R

def polish(src,dst,mode='quick'):
    assert dst.startswith('x4')
    start=time.monotonic()
    x,I,t=initialize(src)
    z,_=load(src)
    y=np.r_[z,23.52001,3.800002]
    t.absorb[:,::2]=alpha[I].T
    t.extras=tuple(sorted(set(np.arange(.125 if mode in ('full','final')else .5,30.001,.125 if mode in ('full','final')else .5))-set(t.fields)))
    n,m=(12,9)if mode in ('full','final')else(8,6)
    energy(t,256,n,m)
    steps=scheme(mode)
    os.environ['WIDE_DISCRETE']='256' if mode=='final' else '0'
    path=[]
    for n,m,cycles in steps:
        with contextlib.redirect_stdout(io.StringIO()) as stream:
            y=run(t,y,n,m,cycles,23.52,3.8,0)
        path.append(stream.getvalue().strip())
    x=np.r_[transfer(y[:33],G[I],W),y[33:],coords[I].ravel(),alpha[I].ravel()]
    val=kkt(x,t,n,m)
    score=loss(t.evaluate(y,n,m)[0]);assert abs(val['value']-score)<1.e-10
    d=optical(y[:33],I,t.slot,*y[33:])
    resolution=256 if mode in ('full','final') else 128
    evals=mtf(d,resolution)
    val.update(src=src,steps=steps,requested=mode,elapsed=time.monotonic()-start,mtf=evals,source_ids=[names[i]for i in I],
        resolution=resolution,estimate=evals['score'][0],T_min=float(np.min(evals['absorption_only_transmission'])),solver=path)
    save(dst,y[:33],I,t.slot,*y[33:],predicted=score,margin=val['slack'],gap=t.gap)
    Path('runs/'+dst+'_wave.json').write_text(json.dumps(val,indent=1)+'\n')
    print(src,dst,mode,score,val['estimate'],val['T_min'],val['slack'],round(val['elapsed'],2),flush=True)

if __name__=='__main__':
    for src in sys.argv[3:]:
        dst=sys.argv[2]+src.removeprefix('x4')
        if Path('runs/'+dst+'_wave.json').exists():continue
        try:polish(src,dst,sys.argv[1])
        except (ValueError,ArithmeticError,FileNotFoundError)as e:print('failed',src,type(e),str(e)[:48],flush=True)
