"""LD01g: measure held-entry ranking error on a factorial glass perturbation.
This is a surrogate audit only. No optimizer or prescription selection.
"""
from half_map import *
from quality_dg import point
from kernel import trace,lattice,rows
from pairing import nearest
import third_order as jet
from scipy.stats import spearmanr
FIELD=np.array([0.,9.8,14.])
XY=np.vstack(([0.,0.],lattice()/15.))
X=rows(FIELD,XY)
def packet(z):
    t=np.stack([trace(z,X,k,False)[0][...,0]for k in range(3)]).reshape((3,3,len(XY),2))
    return t[:,:,1:]-t[:,:,:1]
def rms(a):
    return np.sqrt(np.sum(a**2,axis=-1).mean(axis=(-1,-2,-3)))
def series(z):
    return np.stack([jet.coefficients(z,k)for k in range(3)],axis=-2)

def variants(a,b,ids,s,number,right,rng):
    h=b if right else a
    ni=catalog()[0]
    _,u=np.unique(ni,axis=0,return_index=True)
    def feature(glass):
        return np.c_[glass[:,0],12.*(glass[:,2]-glass[:,1]),70.*((glass[:,0]-glass[:,1])-.3*(glass[:,2]-glass[:,1]))]
    x=feature(ni[u]);q=feature(ni[ids])
    order=u[np.argsort(np.sum((x[None,:,:]-q[:,None,:])**2,axis=-1),axis=1)]
    out=[];skipped=0;charged=0
    for j in range(1200):
        cand=ids.copy()
        idx=rng.choice(3,min(1+len(out)//max(1,number//3),3),replace=False)
        rank=rng.integers(1,(5,18,64)[j%3],len(idx))
        cand[idx]=order[idx,rank]
        if any(np.all(t[0]==cand)for t in out):continue
        v=refit(h,catalog_planes(cand)) if j<240 else refit(h,catalog_planes(cand),power=0.,length=0.)
        if not allowed(v,right):continue
        z=join(a,v,s) if right else join(v,b,s)
        charged+=1
        try:t=packet(z)
        except ArithmeticError:
            skipped+=1;continue
        out.append((cand,v,t))
        if len(out)==number:break
    require(len(out)==number,'too few perturbations')
    g,h0,t=map(np.stack,zip(*out))
    return dict(ids=g,tries=j+1,failed=skipped,charged=charged),h0,t

def quality(y,t,ok):
    x=y.ravel();z=t.ravel()
    idx=np.argsort(np.where(ok,t,np.inf),axis=None,kind='stable')
    r=np.argsort(x,kind='stable')
    best=idx[0];rank=int(np.flatnonzero(r==best)[0])+1
    top4=r[:4]
    valid=ok.ravel()
    return dict(rho=spearmanr(x[valid],z[valid]).statistic,best_rank=rank,
           recall4=len(set(top4)&set(idx[:4]))/4.,valid4=int(valid[top4].sum()),
           log_mae=np.mean(abs(np.log(x[valid]/z[valid]))))

def audit(y,idx,guard,m=12):
    z,g=point(y)
    a,b=half(z),half(z,True)
    seed=[26122604,idx];rng=np.random.default_rng(seed)
    before=packet(z)
    left,A,E=variants(a,b,g[:3],z[18],m,False,rng)
    right,B,G=variants(a,b,g[5:2:-1],z[18],m,True,rng)
    pred=[np.empty((m,m)) for _ in range(3)]
    err=np.zeros((m,m,3));actual=np.zeros((m,m));ok=np.zeros((m,m),dtype=bool)
    B0=np.concatenate([b[None,:],B],axis=0)
    coeff=series(join(np.concatenate([a[None,:],A],axis=0)[:,None,:],B0[None,:,:],z[18]))
    change=(coeff[1:,1:]-coeff[1:,:1])-(coeff[:1,1:]-coeff[:1,:1])
    first=E.reshape(m,-1)
    second=(G-before).reshape(m,-1)
    v,l,r,info=nearest(first,second,4,rank=5)
    for i in range(m):
        for j in range(m):
            est=E[i]+G[j]-before
            deltas=[est]
            for u in [change[i,j]*np.r_[1.,1.,[0.]*6],change[i,j]]:
                t=jet.predict(u,XY,FIELD)
                deltas.append(est+(t[:,:,1:]-t[:,:,:1]))
            for k,fit in enumerate(deltas):pred[k][i,j]=rms(fit)
            try:true=packet(join(A[i],B[j],z[18]))
            except ArithmeticError:continue
            ok[i,j]=True
            actual[i,j]=rms(true)
            for k,fit in enumerate(deltas):err[i,j,k]=rms(fit-true)
        guard.tick(0,1)
    require(np.allclose(np.sort(pred[0],axis=None)[:4],np.sqrt(v/(709*9)),rtol=1.e-10,atol=1.e-11),'certified surrogate')
    return dict(seed=seed,left=left,right=right,exact=actual,valid=ok,
               criterion='sqrt(unpenalized chief-referenced tricolor mean square) mm',
               predicted=pred,discrepancy=err,embedding=info,
               statistics=[quality(e,actual,ok)for e in pred],delta_d=float(np.max(abs(change[:,:,0]))),
               packet_size=6390,independent_packets=int(m*m),single_packets=left['charged']+right['charged']+1)
def summarize(out):
    val=np.array([t['valid']for t in out])
    E=np.array([t['discrepancy']for t in out])
    print('valid',val.sum(),val.size,'median',np.round(1000.*np.median(E[val],axis=0),4),
              'P90',np.round(1000.*np.quantile(E[val],.90,axis=0),4))
    for k in ['rho','best_rank','recall4','valid4','log_mae']:
        a=np.array([[v[k]for v in row['statistics']]for row in out])
        print(k,np.mean(a,axis=0).round(5),np.median(a,axis=0).round(5),np.max(a,axis=0).round(5),
              ('hits '+str((a<=4).sum(axis=0))) if k=='best_rank' else '')
def main():
    root=DATA/'LD01g';guard=Guard(root);out=[]
    for j,(name,v)in enumerate(read(DATA/'DG32/subset.json').items()):
        dest=root/f'{name}.json'
        if not dest.exists():
            t=process_time();b=perf_counter()
            a=audit(v,j,guard)
            save(dest,dict(**a,cpu=process_time()-t,wall=perf_counter()-b))
        out.append(read(dest))
        guard.tick(j+1,16)
    summarize(out)
if __name__=='__main__':main()

