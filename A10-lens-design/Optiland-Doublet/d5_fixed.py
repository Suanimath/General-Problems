"""Local search over 898 positive companions, before any rejection by
interval. Hold the first *shape* fixed in this step. Release it later.
No claim of universal exclusion from local optimisation.
"""
from d5_scale import *
from d5_weld import frame,join
from d5_stationary import ranks
def adapt(src):
    orig='int m=w.m,p=6,cols[NZ]={0,1,2,3,4,5};'
    assert src.count(orig)==1
    return src.replace(orig,'int m=w.m,p=3,cols[NZ]={2,4,5};')
@lru_cache(None)
def lib0():return use_with(kernel.__wrapped__,dict(scaled=adapt))()
small=use_with(solver.batch,dict(kernel=lib0))
def run(tag='d5_fixed',key='d5_bestApex',seed='9284',count='3'):
    x,i,s=load(key);assert s==10
    row=np.load('runs/d5_glassdomain.npz')
    J=row['spectrum'];assert J[0]==i[1]
    rnd=np.random.default_rng(int(seed));tic=time.monotonic();rep=int(count)
    M,h,k=frame(x,i)
    z=M[0,5]
    I=np.column_stack([np.full(len(J)*rep,i[0]),np.tile(J,rep)])
    S=np.full(len(I),s,np.int32)
    X=join(M[0],h[0],k[0],I)
    lock=[0,1,3];X[:,lock]=x[lock]
    for t in range(1,rep):
        ids=np.arange(len(J))*1+t*len(J)
        X[ids,4]=10**rnd.uniform(-1.8,.7,len(J))
        X[ids,5]*=np.exp(rnd.uniform(-1.2,.54,len(J)))
        b=M[0,0]+(10*X[ids,4]-10*x[4])*M[0,2]
        X[ids,2]=100.*(M[0,2]-z+rnd.uniform(-.003,.003,len(J)))/((G[I[ids,1],1]-1)*b)
    assert np.max(abs(X[0,:6]-x[:6]))<1.e-9
    hist=[];print('work',len(X),flush=True)
    for level,(n,m,t,mu,damp) in enumerate(((2,4,35,.9,.027),(4,7,32,6.,.011),(6,9,32,24.,.004),(9,14,34,300.,.001))):
        r,u=small(X,I,S,n,m,t,1.e-6,.44,mu,damp,.8,5)
        assert np.all(X[:,lock]==x[lock])
        row=dict(n=n,m=m,steps=t,budget_per_row=t*5+1,count=len(I),valid=int(sum(r<1.e6)),calls=int(u[:,30].sum()),
            min=float(r.min()),elapsed=time.monotonic()-tic)
        print(level,row,flush=True);hist.append(row)
        if level==1:
            p=ranks(I,r)
            X,I,S=X[p],I[p],S[p]
    ix=np.argsort(r)
    a=[];bad=[]
    for t in ix[:50]:
        try:
            res,g,v=ref.trace(X[t],I[t],s,16,32)
        except ArithmeticError:continue
        a.append(dict(glass=names[I[t,1]],score=res@res,slack=g.min(),EFL=v[9],A=v[16],gap=X[t,4]*10.,second_thickness=X[t,5]*10.))
    print('top',a[:3],flush=True)
    obj=dict(key=key,input_count=len(J),count=rep,seed=int(seed),stages=hist,top=a,elapsed=time.monotonic()-tic)
    assert not Path('models/'+tag+'.npz').exists()
    np.savez_compressed('models/'+tag+'.npz',z=X[ix],I=I[ix],s=S[ix],cost=r[ix],meta=u[ix],group=np.arange(len(ix))//150)
    Path('runs/'+tag+'.json').write_text(json.dumps(obj,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

