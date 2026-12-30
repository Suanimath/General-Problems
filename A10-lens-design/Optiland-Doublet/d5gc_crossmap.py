"""Two-sided table of full Snell residuals plus a fitted mixed response.

Only actual catalog spectra are traced. Every measurement is charged to the
same counter as the local solves. The rank and screening results below apply
to a regularized response model only, not to the nonlinear contest score.
"""
from pathlib import Path
import json,sys,time
import numpy as np
from scipy.linalg import qr
from r2_extended import extend
extend()
from base import names,G,unique
import d5gc_meter as meter
from d5gc_block import physical,optical
from d5gc_chart import key_data
from d5gc_proposals import add_gc,pools

def residual(z,p,s,grid):
    # d5gc_cost writes the full area-weighted residual, all slacks and then
    # a scratch array of detector slopes. Copy before another call uses it.
    ret,b=meter.call(z,p,s,*grid)
    if ret!=1:return None
    n,_,nodes,array=meter.grid(*grid,False)
    y=array[:18*n].reshape(9,n,2)[:,1:-3].ravel().copy()
    assert abs(y@y-b[26])<1.e-10*max(1.,b[26])
    return y

def coordinates(ids,i):
    # An invertible affine map of n_d and the two relative power contrasts.
    # The third component is almost collinear with the second before rotation.
    def a(rows):
        L=G[rows];n=L[:,1]
        w=(L[:,0]-L[:,2])/(n-1.)
        v=(n-L[:,2])/(n-1.)-.30*w
        return np.column_stack([n,w,v])
    return (a(ids)-a([i]))/np.array([.10,.004,.00015])

def samples(A,h=6):
    # Two QR passes to select real, linearly informative material changes.
    # Moderately local changes get the most weight.
    h=min(h,len(A)-1)
    power=np.sum(A*A,1)
    W=A/(1.+power[:,None]/5.)
    q=[]
    while len(q)<h:
        row=qr(W.T,pivoting=True,mode='economic')[2][:min(3,h-len(q))]
        candidates=[int(k) for k in row if np.any(W[k])]
        if not candidates:break
        q+=candidates;W[candidates]=0.
    return np.array(q,dtype=int)
def features(A,B):
    return (A[:,:,None]*B[:,None,:]).reshape(-1,9)
def compensate(move,k,tol):
    a=1./np.maximum(1.,np.max(np.abs(move),axis=1)/2.)
    for j in (0,3,4,5):
        a=np.minimum(a,.91*k[j]/np.maximum(1.e-20,-move[:,j]*tol[j]))
    return move*a[:,None]
def lift(A):
    p,q=np.triu_indices(3)
    return A[:,p]*A[:,q]
def fourth(W):
    # Collect all 3^4 ordered terms by the two unordered pairs.
    table=np.zeros((6,6));p,q=np.triu_indices(3);idx=np.zeros((3,3),int)
    idx[p,q]=np.arange(6);idx[q,p]=np.arange(6)
    v=(W@W.T).reshape(3,3,3,3)
    x,y,z,w=np.indices((3,)*4)
    np.add.at(table,(idx[x,z],idx[y,w]),v)
    return table

def compress(u,v,rank):
    # Common orthogonal projection of two sets of response vectors.
    # An orthonormal approximate range gives a valid tail norm even when
    # the true singular vectors are numerically clustered.
    if rank:
        k=min(rank,u.shape[1])
        Q=np.linalg.eigh(u.T@u+v.T@v)[1][:,-k:]
        U=u@Q;V=v@Q
        e=np.linalg.norm(u-U@Q.T,axis=1)
        f=np.linalg.norm(v-V@Q.T,axis=1)
        return U,V,e,f
    return u[:,:0],v[:,:0],np.linalg.norm(u,axis=1),np.linalg.norm(v,axis=1)
def factor(A,B,u,v,W,rank=16):
    U,V,e,f=compress(u,v,rank)
    # Exact mixed terms and self norms. Only 2*u_i^T*v_j is compressed.
    alpha=2.*np.einsum('nab,na->nb',(u@W.T).reshape(-1,3,3),A)
    beta=2.*np.einsum('nab,nb->na',(v@W.T).reshape(-1,3,3),B)
    F=np.column_stack([np.sum(u*u,1),np.ones(len(u)),2.*U,alpha,A,lift(A)@fourth(W)])
    H=np.column_stack([np.ones(len(v)),np.sum(v*v,1),V,B,beta,lift(B)])
    assert F.shape[1]==U.shape[1]+14==H.shape[1]
    return F,H,e,f

def prepare(t,groups,mixed=True,rank=16,reg=.01,grid=(3,4),h=6):
    initial=meter.read();k=optical(t)
    start=time.process_time()
    tol=np.maximum(abs(k)*.16,[.06,.1,.1,.06,.012,.06])
    i0=t['i'];s=t['s'];f=t['f']
    z0=physical(k,G[i0][None],f)[0];y=residual(z0,i0,s,grid)
    assert y is not None
    eps=2.e-5
    J=[]
    for d in np.diag(tol)*eps:
        pair=physical(np.array([k+d,k-d]),np.broadcast_to(G[i0],(2,2,3)),f)
        plus,minus=[residual(z,i0,s,grid)for z in pair]
        J.append((plus-minus)/(2.*eps))
    J=np.array(J).T
    L=np.vstack([J,np.sqrt(reg/1200.)*np.eye(6)])
    M=L.T@L;solver=-np.linalg.solve(M,J.T)
    rows=[];sides=[];alpha=[];lost=[]
    for side,ids in enumerate(groups):
        pairs=np.tile(i0,(len(ids),1));pairs[:,side]=ids
        Z=physical(k,G[pairs],f)
        data=[residual(z,p,s,grid)for z,p in zip(Z,pairs)]
        keep=np.array([a is not None for a in data])
        active=ids[keep];assert i0[side] in active
        X=np.array([a for a in data if a is not None])
        rows.append(active)
        sides.append(X-.5*y)
        alpha.append(coordinates(active,i0[side]))
        lost.append(int(len(data)-len(active)))
    A,B=alpha;U,V=sides
    W=np.zeros((9,len(y)));probes=0;accepted=0;rank_fit=0
    if mixed:
        ia=samples(A,h);ib=samples(B,h)
        ii=np.repeat(ia,len(ib));jj=np.tile(ib,len(ia))
        P=np.column_stack([rows[0][ii],rows[1][jj]])
        Z=physical(k,G[P],f)
        X=[];E=[]
        for i,j,z,p in zip(ii,jj,Z,P):
            a=residual(z,p,s,grid);probes+=1
            if a is None:continue
            X.append(np.outer(A[i],B[j]).ravel())
            E.append(a-U[i]-V[j])
        accepted=len(X)
        if accepted:
            a=np.array(X);b=np.array(E)
            # Bounded leverage for the least-local combinations.
            weight=1./np.maximum(1.,np.linalg.norm(a,axis=1)/3.)
            W,_,rank_fit,_=np.linalg.lstsq(a*weight[:,None],b*weight[:,None],rcond=1.e-7)
    def project(R):
        move=R@solver.T
        y=move@L.T;y[:,:R.shape[1]]+=R
        return y,move
    u,du=project(U);v,dv=project(V);w,dw=project(W)
    F,H,e,d=factor(A,B,u,v,w,rank)
    counts=meter.read()
    details=dict(grid=list(grid),path_count=counts['rays_started']-initial['rays_started'],
             calls=counts['trace_calls']-initial['trace_calls'],jacobians=1,omitted=lost,
             measured=[len(a)for a in rows],probes=probes,accepted=accepted,fit_rank=int(rank_fit),
             rank=rank,column_count=F.shape[1],quadratic_stationarity=float(np.max(abs(L.T@(L@solver)+J.T))),
             norm_bound=float(2.*e.max()*d.max()),elapsed=time.process_time()-start)
    return dict(ids=rows,A=A,B=B,u=u,v=v,w=w,du=du,dv=dv,dw=dw,F=F,H=H,e=e,d=d,
         k=k,tol=tol,M=M,f=f,details=details,L=L,grid=grid,anchor=i0,s=s)

def recover(r,i,j,verify=False):
    idx=features(r['A'][i],r['B'][j])
    step=r['du'][i]+r['dv'][j]+idx@r['dw']
    clip=compensate(step,r['k'],r['tol'])
    q=clip-step
    u=r['u'][i]+r['v'][j]+idx@r['w']
    uncon=np.sum(u*u,1)
    gap=np.sum((q@r['M'])*q,axis=1)
    if verify:
        proj=u+q@r['L'].T
        mismatch=np.max(abs(np.sum(proj*proj,1)-uncon-gap)/np.maximum(1.,abs(uncon)+abs(gap)))
        assert mismatch<1.e-8,mismatch
        v=np.column_stack([r['ids'][0][i],r['ids'][1][j]])
        return v,clip,proj,uncon,gap,mismatch
    return uncon+gap,clip
def ranking(r,limit=384,check=None):
    F,H,e,d=[r[k]for k in ('F','H','e','d')]
    m,n=len(F),len(H)
    lower=F@H.T
    lower-=2.*e[:,None]*d[None,:]
    scores=lower.ravel()
    limit=min(limit,m*n)
    k=min(len(scores),max(128,2*limit))
    checked=0
    while True:
        if check:check()
        vec=np.argpartition(scores,k-1)[:k]
        i,j=np.divmod(vec,n)
        value=np.empty(k);steps=np.empty((k,6))
        for start in range(0,k,1024):
            if check:check()
            sl=slice(start,start+1024)
            value[sl],steps[sl]=recover(r,i[sl],j[sl])
        checked+=k
        top=np.argsort(value,kind='stable')[:limit]
        bound=float(scores[vec].max());last=float(value[top[-1]])
        if k==m*n or bound>last+1.e-9*max(1.,abs(bound),abs(last)):break
        k=min(2*k,m*n)
    pairs=np.column_stack([r['ids'][0][i[top]],r['ids'][1][j[top]]])
    x=r['k'][None]+steps[top]*r['tol'][None]
    z=physical(x,G[pairs],r['f'])
    details=dict(r['details'],legal=m*n,visited=k,corrected=checked,last_lower=bound,last_scored=last)
    return pairs,z,value[top],details
def test(tag='d5gc_cross',broad='0'):
    out=[]
    for key in ['r3fit90172','r3fit90103','d5_bestApex']:
        t=key_data(key);t['key']=key
        groups=pools(unique,t['i'],22511,48)
        for mode in (False,True):
            r=prepare(t,groups,mixed=mode,rank=8)
            F,H,e,d=[r[k]for k in ('F','H','e','d')]
            i,j=np.indices((len(F),len(H))).reshape(2,-1)
            X,step,proj,uncon,gap,err=recover(r,i,j,True)
            pred=(F@H.T).ravel()
            bound=(2.*e[:,None]*d).ravel()
            delta=np.abs(pred-uncon)-bound
            worst=float(np.max(delta/np.maximum(1.,uncon)))
            assert worst<1.e-10,worst
            P,Z,s,aux=ranking(r,limit=96)
            order=np.argsort(uncon+gap)
            tail=np.max(abs(s-(uncon+gap)[order[:96]])/np.maximum(1.,s))
            assert tail<1.e-10
            # Re-evaluate, without supervision or feedback, an independently
            # selected subset including promising and random pairs.
            rng=np.random.default_rng(6912)
            subset=np.unique(np.r_[order[:48],rng.choice(len(X),96,replace=False)])
            rows=X[subset]
            ks=r['k'][None]+step[subset]*r['tol'][None]
            zz=physical(ks,G[rows],t['f'])
            full=[];found=[]
            for p,z,idx in zip(rows,zz,subset):
                ok,b=meter.call(z,p,t['s'],6,9)
                if ok==1:full.append(b[26]);found.append(idx)
            from scipy.stats import spearmanr
            actual=np.array(full);expected=(uncon+gap)[found]
            corr=float(spearmanr(expected,actual).statistic)
            hit=np.flatnonzero(np.all(X[order]==t['i'][None],axis=1))
            audit=dict(key=key,mixed=mode,subset_checked=len(full),spearman=corr,anchor_rank=int(hit[0])+1,
               factor_above_bound=worst,projected_error=float(err),rank_error=float(tail),
               min_6x9=float(np.min(actual)),min_surrogate=float(np.min(expected)),stats=aux)
            if int(broad):
                groups2=pools(unique,t['i'],22511,0)
                r=prepare(t,groups2,mixed=mode,rank=16)
                P,Z,score,extra=ranking(r,limit=512)
                audit['broad']=dict(extra,first=[names[k] for k in P[0]],score=score[0].item())
                np.savez_compressed('runs/'+tag+'_'+key+('_mixed' if mode else '_additive')+'.npz',I=P,Z=Z,price=score)
            print(audit,flush=True)
            out.append(audit)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,allow_nan=False,indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])
def block(r,P,width=192):
    rows=P[:min(len(P),width)]
    if not np.any(np.all(rows==r['anchor'][None],1)):
        rows=np.vstack([rows,r['anchor']])
    def index(side):
        d={int(x):j for j,x in enumerate(r['ids'][side])}
        return np.array([d[int(x)]for x in rows[:,side]])
    _,_,proj,*rest=recover(r,index(0),index(1),True)
    proj-=proj.mean(0)
    w,U=np.linalg.eigh(proj@proj.T)
    coordinates=U[:,-2:]*np.sqrt(np.maximum(w[-2:],0.))
    return rows,coordinates,float(np.sum(w[-2:])/np.sum(w))
