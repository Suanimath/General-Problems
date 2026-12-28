"""Power-compensated pairs with switching pupil and Snell constraints.

The fixed-multiplier dual and a binding-subset equality predictor nominate
pairs. A new feasible QP and a real-material replay are required for ranking.
"""
from model import *
bulk_index=json.loads(Path('runs/bulk_power.json').read_text())['known']
alpha=np.asarray([bulk_index.get(k,[np.nan]*3) for k in names])
known=np.flatnonzero(np.isfinite(alpha).all(1))
SCALES=np.r_[np.ones(16),np.full(15,3.),1.,.4,.5,.05,np.tile([1.,.70,.55],8)]
from scipy.linalg import solve as symmetric

def fit_model(tag,ridge=2.e-5):
    p=dict(np.load('models/'+tag+'.npz'))
    n=int(p['nf']);A=p['A'][:,:n];B=p['A'][:,n:]
    m=p['mu'];g=p['g'];H=p['H']
    K=H[:n,:n]+np.diag(ridge/SCALES[p['cols'][:n]]**2)
    L=H[:n,n:];T=H[n:,n:];a=p['grad'][:n];b=p['grad'][n:]
    eta=np.flatnonzero(m>1.e-12)
    D=A[eta];F=B[eta]
    u=len(eta)
    Z=np.block([[K,-D.T],[-D,np.zeros((u,u))]])
    rhs=np.vstack([np.column_stack([-a,-L]),np.column_stack([g[eta],F])])
    X=symmetric(Z,rhs,assume_a='sym')
    residual=np.max(abs(Z@X-rhs))
    shift=X[:n,0];S=X[:n,1:]
    red1=b+shift@L-X[n:,0]@F
    cur1=T+L.T@S-F.T@X[n:,1:]
    R0=symmetric(K,np.column_stack([A.T@m-a,-L]),assume_a='sym')
    red2=b+R0[:,0]@L-m@B
    cur2=T+L.T@R0[:,1:]
    assert residual<1.e-7
    sym=float(np.max(abs(cur1-cur1.T)))
    meta=dict(equations=u,residual=float(residual),asymmetry=sym,condition=float(np.linalg.cond(Z)),ridge=ridge)
    return (red1,cur1),(red2,cur2),dict(K=K,L=L,T=T,a=a,b=b,g=g,A=A,B=B,p=p),meta


def pool(source,dst,groups='78,67,68,58,57,56,45,48,46,47,27,28,17,18,12,14,24,15,25,16,26',keep='31',ridges='.000002,.00010'):
    import cupy as cp
    from duty import pace
    t=time.monotonic();candidates={};profiles=[];counts=0
    ns=len(known)
    stats=np.column_stack((coords,alpha))
    for reg in map(float,ridges.split(',')):
        equal,dual,parts,meta=fit_model(source,reg)
        profiles.append(meta);print('KKT',meta,flush=True)
        base=parts['p']['I']
        for form,(p,Q) in enumerate((equal,dual)):
            U=[];V=[]
            for j in range(8):
                idx=slice(6*j,6*j+6)
                q=stats[known]-stats[base[j]]
                U.append(cp.asarray(q))
                V.append(cp.asarray(q@p[idx]+.5*np.sum(q*(q@Q[idx,idx]),axis=1)))
            for key in groups.split(','):
                i,j=[int(s)-1 for s in key]
                assert i!=2 and j!=2 and i<j
                cross=Q[6*i:6*i+6,6*j:6*j+6]
                pace(cp)
                score=V[i][:,None]+V[j][None,:]+(U[i]@cp.asarray(cross))@U[j].T
                counts+=ns**2
                si=int(np.where(known==base[i])[0][0]);sj=int(np.where(known==base[j])[0][0])
                assert abs(float(score[si,sj]))<1.e-13
                score[si,sj]=np.inf
                if j==i+1 and j in (3,7):
                    score[cp.arange(ns),cp.arange(ns)]=np.inf
                order=cp.argpartition(score.ravel(),int(keep))[:int(keep)].get()
                first,second=cp.argsort(score[:,sj])[:int(keep)//2].get(),cp.argsort(score[si])[:int(keep)//2].get()
                top=np.r_[order,first*ns+sj,si*ns+second]
                val=score.ravel()[cp.asarray(top)].get()
                for fn,y in zip(top,val):
                    k,l=divmod(fn,ns)
                    J=base.copy();J[i]=known[k];J[j]=known[l]
                    if J[7]==J[6] or J[2]==J[3]:continue
                    candidates.setdefault(tuple(J),[]).append((reg,form,float(y)))

    out=[]
    for k,l in candidates.items():
        pred=[min([m for _,i,m in l if i==j]or [np.inf])for j in range(2)]
        out.append(pred+[len(l)])
    print(len(candidates),counts,time.monotonic()-t,flush=True)
    np.savez('models/'+dst+'.npz',I=np.array(list(candidates)),p=np.array(out),src=source,base=base)
    Path('runs/'+dst+'_pool.json').write_text(json.dumps(dict(source=source,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),
          solves=profiles,names=groups,counts=counts,width=ns,K=int(keep),retained=len(candidates),elapsed=time.monotonic()-t),indent=1)+'\n')

def rerank(source,dst,reg='.000015',trust='2.6'):
    from s4_lagrange import qp,SCALES as expected
    assert np.array_equal(SCALES,expected)
    t=time.monotonic();a=np.load('models/'+source+'.npz')
    e,d,h,r=fit_model(str(a['src']),float(reg))
    ref=h['p']['I'];X=h['p']['x'];nf=int(h['p']['nf']);v=h['p']['cols'][:nf]
    Q=np.column_stack((coords,alpha))
    G0=Q[ref];w=float(trust)*SCALES[v]
    A=np.vstack([h['A'],np.eye(nf),-np.eye(nf)])
    P=[];jumps=[];step=[];ix=[];unclean=0
    for i,I in enumerate(a['I']):
        y=(Q[I]-G0).ravel()
        gap=np.r_[h['g']+h['B']@y,w,w]
        grad=h['a']+h['L']@y
        try:u,lam,meta=qp(h['K'],grad,gap,A,report=True)
        except np.linalg.LinAlgError:continue
        cost=grad@u+h['b']@y+.5*(u@h['K']@u+y@h['T']@y)
        active=lam[:len(h['g'])]>1.e-11;refa=h['p']['mu']>1.e-11
        if meta['minimum']<-.0000001 or meta['stationarity']>1.e-6 or not np.isfinite(cost):
            unclean+=1;continue
        ix.append(i);step.append(u);jumps.append(y)
        P.append([cost,meta['stationarity'],meta['minimum'],meta['complementarity'],int(np.sum(refa!=active)),np.linalg.norm(y),np.linalg.norm(u/SCALES[v])])

    P=np.asarray(P);order=np.argsort(P[:,0])
    keys=np.array(ix)[order]
    proposal=np.repeat(X[None],len(keys),axis=0)
    proposal[:,v]+=np.asarray(step)[order]
    proposal[:,h['p']['cols'][nf:]]+=np.asarray(jumps)[order]
    np.savez('models/'+dst+'.npz',x=proposal,I=a['I'][keys],pred=P[order],base=ref,xbase=X,original=keys,pool=source)
    note=dict(src=source,model=str(a['src']),fit=r,n=len(a['I']),kept=len(keys),rejected=unclean,elapsed=time.monotonic()-t)
    print(note,flush=True)
    Path('runs/'+dst+'_rerank.json').write_text(json.dumps(note,indent=1)+'\n')
    for i in order[:8]:
        J=a['I'][ix[i]]
        print('best',P[i,0],P[i,4:],[str(k+1)+' '+names[J[k]]for k in np.flatnonzero(J!=ref)],flush=True)

