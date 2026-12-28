"""Follow the constrained throughput vs 20 lp/mm curve at fixed materials.

Report nonnegative shadow prices of binding throughput constraints. The
local price is only a differential prediction. Compare with independent
256/512 pupil integrations at each feasible optical endpoint.
"""
from x4twins import *
from scipy.optimize import nnls

def curve(src,dst,targets,disk='512',p ='lite'):
    assert dst.startswith('x4') and not Path('runs/'+dst+'_path.json').exists()
    targets=list(map(float,targets.split('+')))
    assert np.min(np.diff(targets))>0.
    job,x=chart(src,targets[0],[True]*8);job.split_cap=True
    z,I=load(src);y=merge(np.r_[z,x[33:35]])
    job.zero=int(np.argmax(abs(y[:16])))
    free=np.delete(np.arange(33),[6,job.zero])
    plans=dict(lite=[(5,6,18,256),(7,8,14,int(disk))],tight=[(7,8,21,int(disk)),(9,11,22,int(disk))])
    timing=time.monotonic()
    records=[]
    for j,target in enumerate(targets):
        tag=dst+str(j)
        assert not Path('models/'+tag+'.json').exists()
        job.floor=target;trace=[]
        for n,m,steps,N in plans[p]:
            with contextlib.redirect_stdout(io.StringIO()):
                y=solve(job,y,n,m,steps,N,True,lm=2.e-6,marker=trace,limit=.34)
        r,g,_=state(job,y,n,m,N)
        entry=dict(key=tag,iterations=trace,model=val(r),requested=target,slack=min(g.v),
              E=job.physical_coordinates(y)[33],F=job.physical_coordinates(y)[34])
        if min(g.v)>-1.e-7:
            v=job.physical_coordinates(y)
            active=np.flatnonzero(g.v<1.e-7)
            A=g.j[active][:,free]
            norm=np.linalg.norm(A,axis=1)
            grad=.25*r.v@r.j[:,free]
            mu,err=nnls((A/norm[:,None]).T,grad,maxiter=600)
            mu/=norm
            shadow=mu[active>=len(g.v)-12].sum()
            save(tag,v[:33],I,13,*v[33:35],joint=True,contact_after_element=3,predicted=val(r),gap=job.gap,
              margin=float(min(g.v)),dlimit=job.dlimit,cap_limit=job.cap_limit)
            w=metrics(tag,tag)
            entry.update(local_price=shadow,kkt=err,grid=w['grid'],both=w['both_under_00295'])
            y=v
        entry.update(seconds=time.monotonic()-timing)
        records.append(entry)
        Path('runs/'+dst+'_path.json').write_text(json.dumps(dict(source=src,grid=int(disk),rows=records),indent=1)+'\n')
        print('curve',tag,target,entry['model'],entry.get('local_price'),entry.get('both'),entry['slack'],round(entry['seconds'],3),flush=True)
        if min(g.v)<-1.e-7:break
if __name__=='__main__':curve(*sys.argv[1:])
