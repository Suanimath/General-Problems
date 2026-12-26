"""LD01o. Nonparaxial correction for glass pairs. Diagnostics only."""
import split_rays as sr
from check_ranking import *
from check_half import family
import argparse

def axis(z,seed,guard):
    symp=[];intercept=[];fd=[]
    rng=np.random.default_rng([26122610,seed])
    a,b=half(z),half(z,True)
    # The same unconstrained glass perturbations used in LD01d.
    h=read(DATA/'LD01d'/f'{list(read(DATA/"DG32/subset.json"))[seed]}.json')
    A=refit(a,.65*a[9:]+.35*np.array(h['n1']))
    B=refit(b,.65*b[9:]+.35*np.array(h['n2']))
    u=join(A,b,z[18]);v=join(a,B,z[18]);w=join(A,B,z[18])
    angles=np.array([.60,.45,.3375,.253125,.18984375,.1423828125,.106787109375,.08009033203125])
    def one(q,k,s=1.):
        beam=family(s)
        P=sr.left(q,beam,k,EPD*s)
        y,J=sr.right(q,P,k,True)
        return P,y,J
    errs=[]
    for k in range(3):
        t,xy,D=one(z,k)
        pred=trace(z,family(1.),k,False)[0][...,0]
        symp.append(sr.symplectic(D))
        intercept.append(np.max(abs(pred-xy[:,:2])))
        for j in range(3):
            direction=rng.normal(size=t.shape)*[1.,1.,.03,.03]
            step=1.e-4
            X0,X1,X2,X3=[sr.right(z,t+d*step*direction,k)[0]for d in (-2.,-1.,1.,2.)]
            dp=(X0-X3+8.*(X2-X1))/(12.*step)
            fd.append(np.max(abs(dp-sr.correction(direction,D))))
        seq=[]
        for scale in angles:
            t,x,Q=one(z,k,scale)
            s=sr.left(u,family(scale),k,EPD*scale)
            q,G=sr.right(v,t,k,True)
            l=sr.right(z,s,k)[0]
            r=sr.right(w,s,k)[0]
            cross=(r-q)-(l-x)
            comp=sr.correction(s-t,G-Q)
            def error(V):
                t=V[:,:2].reshape(3,-1,2)
                return np.sqrt(np.sum((t[:,1:]-t[:,:1])**2,axis=-1).mean())
            seq.append([error(cross),error(cross-comp)])
        errs.append(seq)
        guard.tick(0,1)
    require(max(symp)<5.e-10 and max(intercept)<1.e-9 and max(fd)<2.e-7,'section derivatives')
    errs=np.asarray(errs)
    slopes=np.log(errs[:,:-1]/errs[:,1:])/np.log(angles[:-1]/angles[1:])[None,:,None]
    return dict(symplectic=max(symp),max_intercept=max(intercept),max_finite_difference=max(fd),
               sizes=angles,error=errs,slopes=slopes)

def project(y):
    h=y.reshape((3,3,len(XY),2))
    return h[:,:,1:]-h[:,:,:1]
def batch(z,t,grad):
    q=[sr.right(z,s,k,grad)for k,s in enumerate(t)]
    y=np.array([r[0][:,:2]for r in q])
    J=np.array([r[1][:,:2]for r in q]) if grad else None
    return project(y),J

def factorial(y,idx,ref,guard):
    z,g=point(y)
    a,b=half(z),half(z,True)
    rng=np.random.default_rng(ref['seed'])
    m=len(ref['left']['ids'])
    left,A,E=variants(a,b,g[:3],z[18],m,False,rng)
    right,B,G=variants(a,b,g[5:2:-1],z[18],m,True,rng)
    for key,x in [('left',left),('right',right)]:
        require((x['ids']==ref[key]['ids']).all(),'changed LD01g perturbations')
    X0=np.stack([sr.left(z,X,k)for k in range(3)])
    r0,Q0=batch(z,X0,True)
    errors=[np.max(abs(r0-packet(z)))]
    Dx=[];Jac=[]
    for i in range(m):
        u=join(A[i],b,z[18])
        v=join(a,B[i],z[18])
        t=np.stack([sr.left(u,X,k)for k in range(3)])
        K,J=batch(v,X0,True)
        err=max(np.max(abs(batch(u,t,False)[0]-E[i])),np.max(abs(K-G[i])))
        errors.append(err)
        Dx.append(t-X0);Jac.append(J-Q0)
        guard.tick(0,1)
    require(max(errors)<1.e-8,'split path')
    err=np.zeros((m,m))
    new=np.zeros((m,m));exact=np.array(ref['exact']);valid=np.array(ref['valid'])
    for i in range(m):
        for j in range(m):
            y=E[i]+G[j]-r0+project(sr.correction(Dx[i],Jac[j]))
            new[i,j]=rms(y)
            if not valid[i,j]:continue
            t=packet(join(A[i],B[j],z[18]))
            require(abs(rms(t)-exact[i,j])<1.e-9,'changed reference')
            err[i,j]=rms(t-y)
        guard.tick(0,1)
    return dict(max_intercept=max(errors),estimate=new,vector_error=err,
              quality=quality(new,exact,valid),
              reference_validation=int(valid.sum()),single_inputs=left['charged']+right['charged']+1,
              derivative_packets_in_slices=m+1,packet=6390)
def summary(data):
    stats=[];rank=[];slope=[];worst=[]
    for name,entry in data.items():
        v=read(DATA/'LD01g'/f'{name}.json')
        old=np.array(v['discrepancy'])
        a=entry['audit']
        new=np.array(a['vector_error'])
        values=np.concatenate([old,new[...,None]],axis=-1)
        stats.append(values[np.asarray(v['valid'])])
        rank.append(v['statistics']+[a['quality']])
        q=entry['axis']
        slope.append(q['slopes'])
        worst.append([q['symplectic'],q['max_intercept'],q['max_finite_difference'],a['max_intercept']])
    t=1000.*np.concatenate(stats)
    out=dict(n=len(t),errors=np.max(worst,axis=0),median_order=np.median(slope,axis=0),
             models=['additive','chromatic1','chromatic3','stop-Jacobian'],
             med=np.median(t,axis=0),p90=np.quantile(t,.90,axis=0),p99=np.quantile(t,.99,axis=0),
             improvement=np.mean(t[:,-1:]<t[:,:3],axis=0))
    for key in ['best_rank','recall4','rho','log_mae']:
        out[key]=np.mean([[v[key]for v in row]for row in rank],axis=0)
    return out
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--jacobians-only',action='store_true')
    a=ap.parse_args()
    root=DATA/'LD01o';guard=Guard(root)
    results={}
    for i,(k,v)in enumerate(read(DATA/'DG32/subset.json').items()):
        p=root/f'{k}.json'
        if p.exists():x=read(p)
        else:
            r=process_time();w=perf_counter()
            x=dict(axis=axis(point(v)[0],i,guard),axis_cpu=process_time()-r,axis_wall=perf_counter()-w)
            save(p,x)
        if not a.jacobians_only and 'audit'not in x:
            r=process_time();w=perf_counter()
            v0=read(DATA/'LD01g'/f'{k}.json')
            x['audit']=factorial(v,i,v0,guard)
            x.update(cpu=process_time()-r,wall=perf_counter()-w)
            save(p,x)
        print(i,k,x['axis']['symplectic'],x['axis']['max_finite_difference'],flush=True)
        results[k]=x
        guard.tick(i+1,16)
    if not a.jacobians_only:
        y=summary(results)
        save(root/'summary.json',y)
        print(y)
    else:print(np.median([x['axis']['slopes'] for x in results.values()],axis=0))
if __name__=='__main__':main()

