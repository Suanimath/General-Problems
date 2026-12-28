"""Gauge-fixed continuation of material spectra along a discrete KKT proposal.
Intermediate glasses are mathematical relaxations, only endpoints use the catalogue.
"""
from q4_pivot import *
def one(a,d,I,y,levels,F,paths):
    base=a['x'];target=h[I].reshape(18)
    dd=target-base[25:]
    n=len(levels)
    # Exact local inequality-constrained QP along the continuous chord.
    z={**a}
    init=base.copy()
    z['x']=init
    X=[];rows=[]
    p0=base.copy();p1=base.copy();q0=0.;q1=0.
    for i,t in enumerate(levels):
        z['x']=base.copy();z['x'][25:]+=(1.-t)*dd
        val,u,mu,slack=shapes(z,np.array([I]))
        x=p1.copy()
        if q1>q0:
            x[:25]+=(p1[:25]-p0[:25])*min(.95,(t-q1)/(q1-q0))
        else:x[geoid]+=u[0]/metric[geoid]
        x[25:]=base[25:]+t*dd
        if len(levels)>1 and t==1.:x[25:]=target
        if n==1:x=y.copy()
        if t<1.:
            x,s=chain(x,paths[0],2.e-4)
            x,r=tune(x,F,450.,16,1.e-5,5)
        else:
            x,s=chain(x,paths[1],3.e-4)
            x,r=tune(x,F,3500.,35,1.e-5,5)
        res=F(x,1,5)
        if res is None:return None
        Y,S=res
        cost=float(np.linalg.norm(Y[0]))
        diff=(x[geoid]-base[geoid])*metric[geoid]-u[0]
        X.append(x.copy())
        rows.append(dict(t=float(t),rms=cost,lagrange_sq=float(val[0]),min_slack=float(S[0].min()),
            active=np.flatnonzero(S[0]<1.e-6).tolist(),model_active=np.where(mu[0]>1e-7)[0].tolist(),
            difference=float(np.linalg.norm(diff))))
        p0,p1=p1,x;q0,q1=q1,t
    return np.array(X),rows
def replay(label,source,limit='8',dense='1'):
    doc=read('runs/'+source+'.json')
    a=dict(np.load('models/'+doc['source']+'.npz'))
    d=read('models/'+doc['source']+'.json')
    v=np.load('models/'+source+'.npz')
    F=CPU(d,14)
    p=[stages(d,((13,35.,20),)),stages(d,((4,1.2,50),(7,12.,57),(13,130.,65),(14,460.,40)))]
    levels=np.r_[.002,.01,.025,.05,.1,.2,.3,.4,.5,.6,.7,.8,.9,1.]if int(dense)else np.r_[.05,.2,.4,.6,.8,1.]
    archive=[];table=[]
    for j,I in enumerate(v['I'][:int(limit)]):
        rec=[];ids=desc(I)
        for mode in ['direct','power','continuous']:
            y=v['x'][j].copy()
            if mode=='power':y[:25]=a['x'][:25]
            lv=levels if mode=='continuous' else [1.]
            z=one(a,d,I,y,lv,F,p)
            if z is None:continue
            X,rows=z
            archive.append(X[-1]);rec.append(dict(mode=mode,archive_index=len(archive)-1,trials=rows))
            print(j,mode,'end',rows[-1]['rms'],'pred',rows[-1]['lagrange_sq']**.5,'slack',rows[-1]['min_slack'],flush=True)
        table.append(dict(index=j,ids=ids,paths=rec))
    save('runs/'+label+'.json',dict(input=source,hash=sha('models/'+source+'.npz'),levels=levels.tolist(),
          mode=d['slot'],paths=table))
    np.savez_compressed('models/'+label+'.npz',x=archive)
if __name__=='__main__':replay(*sys.argv[1:])
