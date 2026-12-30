"""Close a continuous branch on real catalogue points. The tangent ranks
only discrete sets, geometry and illumination are replayed afterwards."""
from w5_flow import *
from scipy.linalg import solve
from scipy.optimize import nnls,lsq_linear
from itertools import product
def load_branch(start):
    with np.load('models/'+start+'.npz') as p:
        return str(p['source']),p['x'],p['goal'],tuple(int(k) for k in p['free'])
def spline(y,ids):
    a=np.array([*range(35,59),*range(59,83)]).reshape(2,8,3).transpose(1,0,2)
    return a[list(ids)].reshape(-1)
def condense(M,pt,ridge=1.e-6,active='binding'):
    v=M.var
    r,J,g,A,s=pt;R=J[:,v]
    H=.25*R.T@R
    c=.25*r@R
    K=H+np.diag(ridge/M.sc**2)
    step,mu,meta=qp(K,c,g,A[:,v],report=True)
    idx=np.flatnonzero(mu>1.e-11)
    if active=='faces':
        idx=np.where(g<1.e-6)[0]
        from scipy.linalg import qr
        q,d,k=qr(A[idx][:,v].T,pivoting=True)
        keep=np.count_nonzero(abs(np.diag(d))>1.e-8)
        idx=idx[k[:keep]]
    return K,c,idx,mu,meta
def tangent(M,pt,ids,ridge,active='binding'):
    v=M.var;z=spline(None,ids)
    r,J,g,A,s=pt
    R=J[:,v];T=J[:,z];B=A[:,z]
    K,c,idx,mu,meta=condense(M,pt,ridge,active)
    D=A[idx][:,v];E=B[idx]
    L=.25*R.T@T;u,r0=len(idx),len(v)
    mat=np.block([[K,-D.T],[-D,np.zeros((u,u))]])
    rhs=np.block([[-c[:,None],-L],[g[idx,None],E]])
    sol=solve(mat,rhs,assume_a='sym')
    shift=sol[:r0,0];S=sol[:r0,1:]
    b=.25*r@T+shift@L-sol[r0:,0]@E
    Q=.25*T.T@T+L.T@S-E.T@sol[r0:,1:]
    err=mat@sol-rhs
    notes=dict(total=len(g),active=idx.tolist(),stat=meta,res_station=float(abs(err[:r0]).max()),
        res_active=float(abs(err[r0:]).max(initial=0.)),asym=float(abs(Q-Q.T).max()),ridge=float(ridge))
    assert max(notes[k] for k in ['res_station','res_active','asym'])<1.e-6
    return b,(Q+Q.T)*.5,shift,S,notes
def catalogue():
    tab=np.column_stack((U,alpha))
    use=ordinary
    use=use[np.sort(np.unique(np.round(tab[use],11),axis=0,return_index=True)[1])]
    return tab,use
def columns(ids,tab,use,b,Q,y,magnitude=.0):
    y0=y[spline(y,ids)].reshape(-1,6)
    delta=tab[use][None]-y0[:,None]
    V=[]
    for k,d in enumerate(delta):
        j=slice(k*6,k*6+6)
        p=d@b[j]+.5*np.sum(d*(d@Q[j,j]),axis=1)
        V.append(p+magnitude*np.sum(d[:,:3]**2,axis=1))
    return delta,np.array(V)


def choices(y,ids,tab,use,delta,V,b,Q,width):
    picks=[]
    for k,i in enumerate(ids):
        d=delta[k];s=V[k];n=width[k]
        j=np.arange(6*k,6*k+6)
        a=np.setdiff1d(np.arange(len(b)),j)
        ax=Q[np.ix_(a,j)]
        denom=np.tile([1.,.7,.6,.016,.01,.01],len(ids)-1)
        T=Q[np.ix_(a,a)]+np.diag(.000005/denom**2)
        X=solve(T,np.column_stack([ax,b[a]]),assume_a='pos')
        red=s-d@(ax.T@X[:,6])-.5*np.sum(d*(d@(ax.T@X[:,:6])),axis=1)
        local=np.sum((d/np.array([1.,.7,.7,.035,.015,.015]))**2,axis=1)
        order=(np.argsort(s),np.argsort(red),np.argsort(local),np.argsort(s+local*.0001))
        q=list(dict.fromkeys(int(a[l]) for l in range(n) for a in order))[:n]
        picks.append(np.array(q,int))
    return picks

def exact(d,v,Q,pick,keep=42):
    # Meet at a split, combine all internal and crossing quadratic terms.
    # Slabs avoid holding the product in host RAM.
    cut=2 if len(pick)<=5 else 3
    def block(start,end):
        X=np.array(list(product(*pick[start:end])),int)
        S=np.column_stack([d[start+i,g]for i,g in enumerate(X.T)])
        cost=np.zeros(len(X))
        for k,a in enumerate(X.T):
            j=start+k;cost+=v[j,a]
            if k:cost+=np.sum((S[:,:6*k]@Q[6*start:6*j,6*j:6*j+6])*d[j,a],axis=1)
        return X,S,cost
    l,u,x=block(0,cut);r,w,z=block(cut,len(pick))
    cross=u@Q[:6*cut,6*cut:]
    top=[]
    for i in range(0,len(l),max(1,800000//len(r))):
        a=slice(i,i+max(1,800000//len(r)))
        score=(cross[a]@w.T+x[a,None]+z[None,:]).ravel()
        ids=np.argpartition(score,min(keep,len(score))-1)[:keep]
        top.extend((score[idx],int(i+idx//len(r)),int(idx%len(r)))for idx in ids)
    return [(value,np.r_[l[i],r[j]])for value,i,j in sorted(top)[:keep]],len(l)*len(r)


def generate(start,tag,sel='24567',width='47,47,39,8,6',discrete='0',k='38'):
    t=time.monotonic();tc=time.process_time();hist=w5_stats.read()
    ref,y,I,free=load_branch(start)
    ids=pairs(sel)
    assert set(ids)==set(free)
    M=Model(ref,(),(),1000,n=5,m=7,disk=int(discrete),ds=.25)
    p=M.evaluate(y);assert p is not None
    q=spec(y,I)
    v=M.var;z=spline(y,ids)
    other=np.setdiff1d(np.arange(len(y)),z)
    assert max(abs(q[other]-y[other]))<1.e-8
    tab,use=catalogue();width=list(map(int,width.split(',')))
    print('anchor',start,p[4],min(p[2]),len(use),flush=True)
    choices0={};passes=[]
    for ridge in [1.5e-6,.000012,.00000025,.000075]:
        b,Q,shift,S,note=tangent(M,p,ids,ridge)
        for mag in [0.,.000025]:
            d,V=columns(ids,tab,use,b,Q,y,mag)
            keep=choices(y,ids,tab,use,d,V,b,Q,width)
            cand,count=exact(d,V,Q,keep,int(k))
            passes.append(dict(**note,mag=mag,count=count,first=cand[0][0],widths=list(map(len,keep))))
            print(ridge,mag,round(cand[0][0],10),count,note['res_station'],note['res_active'],note['asym'],flush=True)
            for i,(price,zeta) in enumerate(cand):
                J=I.copy();J[list(ids)]=use[zeta]
                choices0.setdefault(tuple(J),[]).append((i,price,ridge,mag))
    print('candidates',len(choices0),flush=True)
    rec=[];fail=0
    a,b,c,d,s=p
    for ids0,plans in choices0.items():
        J=np.array(ids0);dy=spec(y,J)-y
        for eps in [.0000009,.000012]:
            dd,mu,size,L,po,K=M.step(p,dy,eps,.99,.0006)
            gain=.25*((a+.5*(b@dd))@(b@dd))
            if po<-.0004 or not np.isfinite(gain) or size>2.5:
                fail+=1;continue
            rec.append((gain,size,po,L,min(q[0]for q in plans),J,y+dd))
    rec.sort(key=lambda r:r[0])
    seen=set();cut=[]
    for w in rec:
        if tuple(w[5]) in seen:continue
        cut.append(w);seen.add(tuple(w[5]))
    for row in cut[:5]:print('pick',row[0:3],[names[i]for i in row[5]],flush=True)
    assert cut
    np.savez('models/'+tag+'.npz',src=start,ref=ref,x0=y,Y=np.array([q[-1]for q in cut]),I=np.array([q[5] for q in cut]),info=np.array([q[:5]for q in cut]))
    report=dict(start=start,accepted=len(cut),failed=fail,generated=len(choices0),anchor=p[4],groups=passes,stats=stat(t,tc,hist,M))
    Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')

