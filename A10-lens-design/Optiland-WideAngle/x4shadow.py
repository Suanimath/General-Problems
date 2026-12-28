"""Finite-motion test of optical exposure shadow prices on a fixed catalog."""
from x4mount import *
import contextlib, io

def pricing(job,y,n,m):
    r,g,M=state(job,y,n,m,256)
    idx=np.flatnonzero(g.v<2.e-7)
    cols=np.delete(np.arange(33),job.zero)
    G=g.j[idx][:,cols];scale=np.linalg.norm(G,axis=1)
    h=.25*r.v@r.j[:,cols]
    mu,res=nnls((G/scale[:,None]).T,h,maxiter=180)
    mu/=scale
    active=idx>=len(g.v)-12
    Tindex=idx[active]-len(g.v)+12
    return dict(predicted=val(r),stationary=res,raw_norm=np.linalg.norm(h),
                slack=float(min(g.v)),floor=job.floor,minimum=float(job.T.v.min()),
                active_T=Tindex.tolist(),total_price=float(mu[active].sum()))

def experiment(src,center,step=.001,n=6,m=7):
    assert src.startswith('x4')
    z,I=load(src)
    job,_=bright(src,fix=[True]*8,gridstep=.125,floor=center)
    job.zero=int(np.argmax(abs(z[:16])))
    y0=np.r_[z,E0,F0]
    rows={}
    for direction in (0,-1,1):
        job.floor=center+step*direction
        with contextlib.redirect_stdout(io.StringIO()):
            y=solve(job,y0,n,m,26,256,True,lm=5.e-7)
        item=pricing(job,y,n,m)
        r=mtf(optical(y[:33],I,job.slot,*y[33:35]),256)
        item.update(score256=r['score'][0],T256=float(np.min(r['absorption_only_transmission'])))
        print(src,direction,item,flush=True)
        if direction==0:y0=y.copy()
        rows[direction]=item
    d1=(rows[1]['predicted']-rows[-1]['predicted'])/(2.*step)
    d2=(rows[1]['score256']-rows[-1]['score256'])/(2.*step)
    result=dict(src=src,n=n,m=m,variation=step,records=rows,total_price=rows[0]['total_price'],
           derivative_model=d1,derivative_256=d2,defect_model=d1-rows[0]['total_price'],
           defect_256=d2-rows[0]['total_price'])
    Path('runs/'+src+'_price_check.json').write_text(json.dumps(result,indent=1)+'\n')
    print(src,'slope',rows[0]['total_price'],d1,d2,flush=True)
if __name__=='__main__':
    for arg in sys.argv[1:]:
        src,c,d=arg.split(',')
        experiment(src,float(c),float(d))

