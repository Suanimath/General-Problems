"""High-throughput optical-depth constraint in the KKT material chart.
Local transmission is an engineering objective, not a contest constraint.
All clipped or unknown materials are excluded from mode proposals.
"""
from s4_round import *
from optimize import geom, raw, convert

def logthrough(job,x):
    a=geom(x,job.I,job.slot)
    idx=job.idx.copy();idx[:,::2]=a.v[40:64].reshape(8,3).T
    absorb=job.absorb.copy();absorb[:,::2]=a.v[64:].reshape(8,3).T
    p=np.array([[raw(a.v,job.slot,idx[w],absorb[w],t,job.nodes[5:],6)for w in range(3)]for t in job.fields])
    pr=convert(p,a)
    T=((2.*pr[:,:,:,5]).exp()*job.energy_weights).sum(2)
    return np.log(T.v.ravel()),T.j.reshape(-1,len(x))/T.v.reshape(-1,1)

def predicted(job,x,t,mult):
    v=np.r_[x,alpha[job.I].ravel()]
    a,b=logthrough(job,v)
    d=np.random.default_rng(18850).normal(size=len(v))
    d[33:35]=0.;d/=np.linalg.norm(d)
    h=2.e-6
    obs=(logthrough(job,v+h*d)[0]-logthrough(job,v-h*d)[0])/(2*h)
    err=np.max(abs(obs-b@d))
    assert err<1.e-5
    Q,D,S,Q0=profile(t,mult)
    b=b[:,t[4]]
    C=np.column_stack((a,b[:,32:]))+b[:,:32]@D
    return Q,D,S,Q0,C,float(err)

def space(job,x,columns,reach):
    # Represent every *actual* catalog choice in 6D, leaving relaxed materials in the center only.
    base=np.column_stack((x[35:].reshape(8,3),alpha[job.I]))
    library=np.column_stack((coords,alpha))
    z1=[]
    for j in range(8):
        ids=known[(alpha[known].max(1)<.022)&(known!=grey)]
        if job.lock[j]:ids=np.array([job.I[j]])
        dv=library[ids]-base[j]
        delta=np.linalg.norm(dv[:,:3],axis=1)
        if np.min(delta)>reach:reach=1.05*np.min(delta)
        take=np.nonzero(delta<reach)[0];take=take[np.argsort(delta[take])]
        z1.append((columns[j],ids[take],dv[take]))
    return z1

def scenarios(job,x,t,mult,out,target=.661,seed=42391):
    Q,D,S,Q0,C,err=predicted(job,x,t,mult)
    rng=np.random.default_rng(seed)
    cols=1+np.arange(48).reshape(8,6)
    free=np.flatnonzero(~job.lock)
    scales=SCALES[t[4][:32]]
    B=D/scales[:,None]
    # The local score is quadratic and the log-transmission lateral limit is
    # affine. For fixed choices in all but one slot the positive part of the
    # violation is an exact penalty with a bounded, nonnegative multiplier.
    costs=[]
    for radius,multT,charge,trust in [(.84,9.e-4,1.e-6,1.),(1.43,9.e-4,2.e-7,1.3),
                                      (1.65,2.5e-4,1.e-7,1.5),(.68,3.e-4,1.e-6,.75)]:
        menus=space(job,x,cols,radius)
        count=23
        A=Q.copy()
        A[1:,1:]+=charge*np.eye(48)
        idx=np.zeros((count,8),int)
        Z=np.zeros((count,49));Z[:,0]=1.
        cat=[]
        for j,(p,ids,df)in enumerate(menus):
            K=min(20,len(ids))
            sub=(rng.random(count)**2*K).astype(int);sub[0]=0
            Z[:,p]=df[sub];idx[:,j]=ids[sub]
            base=np.sum(df*(df@A[np.ix_(p,p)]),axis=1)
            cat.append((p,ids,df,base,df@C[:,p].T))
        def collect():
            score=np.sum(Z*(Z@Q0),axis=1)
            predicted=np.sum(Z*(Z@A),axis=1)
            transmission=np.exp((Z@C.T).min(axis=1))
            motion=abs(Z@B.T).max(axis=1)
            slack=(Z@S.T).min(axis=1)
            rank=predicted+multT*np.maximum(0,np.log(target/transmission))+8.e-6*np.maximum(motion-trust,0.)**2+7.e-5*np.maximum(-slack-.002,0.)
            for q in np.argsort(rank):
                a=tuple(idx[q]);row=(float(rank[q]),float(score[q]),float(motion[q]),float(slack[q]),mult,float(transmission[q]),float(err),float(radius))
                if a not in out or row[0]<out[a][0][0]:
                    d=np.zeros(59);d[t[4][:32]]=D@Z[q];out[a]=(row,d)
        collect()
        for sweep in range(10):
            before=idx.copy()
            for j in rng.permutation(free):
                p,ids,df,base,through=cat[j]
                Z[:,p]=0.
                cand=(2.*Z@A[:,p])@df.T+base
                logT=Z@C.T
                bad=np.maximum(0.,np.log(target)-np.min(logT[:,None,:]+through[None,:,:],axis=2))
                cand+=multT*bad
                if sweep<2:
                    # Keep material diversity during the first relaxed Gauss-Seidel sweeps.
                    cand+=rng.normal(size=cand.shape)*(2.e-6 if sweep==0 else 4.e-7)
                k=np.argmin(cand,axis=1)
                Z[:,p]=df[k];idx[:,j]=ids[k]
            collect()
            if np.array_equal(before,idx):break

def sweep(source,tag,kind='soft',target='0.661'):
    assert tag.startswith(('x4','s4'))
    if kind=='soft':
        p=np.load('models/'+source+'.npz');ref=json.load(open('runs/'+source+'.json'))['key']
        job,x=setup(ref,p['lock'],gridstep=.25,X=p['x'],I=p['I'])
    else:
        ref=source;job,x=setup(ref,gridstep=.25)
    ngrey=int((job.I==grey).sum())
    assert ngrey in (1,2) and job.lock[job.I==grey].all()
    t=tangent(job,x,6,7,False)
    out={}
    start=time.monotonic()
    for k,mult in enumerate([8.e-7,1.5e-7,3.e-6,3.e-8,1.4e-5]):
        scenarios(job,x,t,mult,out,float(target),seed=124852+k)
        print(source,tag,k,len(out),min(a[0]for a in out.values()),round(time.monotonic()-start,3),flush=True)
    seq=sorted(out,key=lambda a:out[a][0][0])[:540]
    ids=np.asarray(seq,int);d=np.stack([out[a][1]for a in seq]);info=np.array([out[a][0]for a in seq])
    assert ((ids==grey).sum(axis=1)==ngrey).all()
    np.savez('models/'+tag+'.npz',base=x,I=ids,d=d,info=info,ref=ref,slot=job.slot,source=source)
    with open('runs/'+tag+'.csv','w',newline='')as fp:
        w=csv.writer(fp)
        w.writerow(['row','merit','estimate','scaled_max_move','predicted_min_slack','lambda','T_min','dT_check','radius']+['glass_'+str(i+1) for i in range(8)])
        for i,I in enumerate(ids):w.writerow([i,*info[i],*[names[k]for k in I]])
if __name__=='__main__':sweep(*sys.argv[1:])

