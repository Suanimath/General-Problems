"""Propose a *pair* substitution as one categorical decision.

The physical map is built from d-line interface powers, reduced propagation
lengths, all six F/d/C index samples, a cubic wave-aberration response and
one common focus response measured on true rays. It is a proposal only.
"""
import numpy as np,sys,json
from pathlib import Path
from r2_extended import extend
extend()
from base import G,load,unique,V
from d5gc_buch import setup,coefficients,reconstruct,omega
from d5gc_target import images,gram
from d5gc_energy import entries,schur
from d5gc_chart import key_data,color,existing,focus,raymap,frame
from d5gc_expert import Problem,Variable

def optical(t):
    p,d=setup(t)
    return np.array([*p[:3],*d])
def physical(k,L,f):
    """The last curvature and detector are analytically eliminated downstream."""
    n,m=L[:,:,1].T
    K=np.broadcast_to(k,(len(L),6))
    p=K[:,:3]
    D=K[:,3:]
    curv=p/np.column_stack([n-1.,1.-n,m-1.])
    mm=D*np.column_stack([n,np.ones(len(n)),m])
    Z=np.zeros((len(L),9))
    Z[:,:3]=100./f*curv;Z[:,3:6]=f/10.*mm;Z[:,7]=.5;Z[:,8]=f-100.
    return Z
def observables(k,L,df):
    """S,Q,E,P and the F/d, C/d sensor transfer contrasts.

    For current d-line powers and reduced spacings there is no material
    derivative of the d-line paraxial heights. All d Seidel terms are
    sums of separate front and rear contributions at this state.
    """
    M=len(L);K=np.broadcast_to(k,(M,6))
    w=np.ones((M,3));v=np.zeros_like(w)
    A,B,C,D=w,v,v,w
    S=Q=E=T=0.
    N=(w,L[:,0],w,L[:,1],w)
    for j in range(4):
        a,b=N[j:j+2]
        p=(C[:,1]+1.)/A[:,1]if j==3 else K[:,j]
        c=p/(b[:,1]-a[:,1])
        pcol=c[:,None]*(b-a)
        U=C-pcol*A;W=D-pcol*B
        m=C[:,1]+a[:,1]*c*A[:,1]
        h=D[:,1]+a[:,1]*c*B[:,1]
        z=A[:,1]*(C[:,1]/a[:,1]**2-U[:,1]/b[:,1]**2)
        S=S+z*m*m;Q=Q+z*m*h;E=E+z*h*h;T=T+p/(a[:,1]*b[:,1])
        if j<3:
            tau=K[:,j+3,None]*b[:,1,None]/b
            A=A+U*tau;B=B+W*tau
        C=U;D=W
    X=A+(A[:,1,None]+df)*C
    Y=B+(A[:,1,None]+df)*D
    return np.column_stack([S,Q,E,T,X[:,[0,2]]-X[:,1,None],Y[:,[0,2]]-Y[:,1,None]])
def algebraic_jac(k,L,df,scale):
    K=k+np.diag(scale)*1.e-24j
    return observables(K,np.broadcast_to(L,(6,2,3)),df).imag.T*1.e24
def load_frame(t,strength=.01):
    """The same 8x24 two-plane ray measurement provides 8-mode and GC maps."""
    k=optical(t);L=t['L']
    # Relative d power/translation scales, except the small air spacing.
    scale=np.maximum(abs(k)*.16,[.06,.1,.1,.06,.012,.06])
    n,m=8,24
    X,VV,p,w,_,f=images(t['key'],n,m)
    q=entries(X,VV,p,f);GG,CC=gram(q,VV,w)
    # Eliminate the one common image distance before solving geometry changes.
    H,_,_,_=schur(GG,CC)
    spec=np.array([0,5,6,7,8,9])
    G0=GG[spec[:,None],spec[None]];C0=CC[spec[:,None],spec[None]]
    J=G0+C0
    dy=np.linalg.solve(J[1:,1:],-J[1:,0])
    goal=np.array(color(t['frame'],t['X'],t['Y'],L[None],t['Z'])).ravel()
    goal+=np.array([dy[0]-dy[1],dy[2]-dy[3]])
    # Sensitivity of all leading modes in the same feed-forward optical frame.
    df=t['Z']-t['M'][0]
    z0=observables(k,L[None],df)[0]
    A=algebraic_jac(k,L,df,scale)
    P=np.vstack([np.zeros(6),A])
    response=-np.linalg.solve(P.T@H@P+strength*np.eye(6),P.T@H)
    # Factorization only defines coordinates for clustering. Scores use H.
    diag=np.sqrt(np.maximum(np.diag(H),1.e-24))
    W=H/diag[:,None]/diag[None,:]
    a,V0=np.linalg.eigh(W)
    assert a[0]>-1.e-10
    W=diag[:,None]*V0*np.sqrt(np.maximum(a,0.))[None]
    obs=dict(opt=k,tol=scale,df=df,H=H,A=A,origin=z0,response=response,
             sqrt_H=W,regularizer=strength)
    r=dict(t,activation=obs,G=G0,C=C0,goal=goal)
    return r,2*3*3*(n*m+1)
def regression(t,P,realize=True):
    q=t['activation'];k=q['opt'];Z=observables(k,G[P],q['df'])
    residual=np.column_stack([np.ones(len(P)),Z-q['origin']])
    move=residual@q['response'].T
    # Clip the same predictor, without comparing against untraced roots.
    a=1./np.maximum(1.,np.max(np.abs(move),axis=1)/2.)
    for j in (0,3,4,5):
        a=np.minimum(a,.91*k[j]/np.maximum(1.e-20,-move[:,j]*q['tol'][j]))
    step=move*a[:,None]
    if realize:
        # The full linear step can overshoot on a new glass. Evaluate the
        # anchor and three positive steps in the nonlinear model. The common
        # zero step makes every pair at least as good as its own d-line seed.
        merit=np.einsum('ni,ij,nj->n',residual,q['H'],residual)
        original=step;step=np.zeros_like(original)
        for weight in (1.,.5,.125):
            next_step=weight*original
            x=k[None]+next_step*q['tol']
            trial=residual.copy()
            trial[:,1:]=observables(x,G[P],q['df'])-q['origin']
            val=np.einsum('ni,ij,nj->n',trial,q['H'],trial)+q['regularizer']*np.sum(next_step**2,1)
            good=val<merit
            step[good]=next_step[good];residual[good]=trial[good];merit[good]=val[good]
    else:
        residual[:,1:]+=step@q['A'].T
        merit=np.einsum('ni,ij,nj->n',residual,q['H'],residual)+q['regularizer']*np.sum(step**2,1)
    pos=k[None]+step*q['tol']
    return merit,residual,step,pos
def ranking(t,P,coarse=False):
    # Preliminary all-pair screening with pupil physics. Refine the leading
    # part using the full nonlinear eight-mode map, recording both counts.
    scores=regression(t,P,False)[0]
    order=np.argsort(scores,kind='stable')
    if coarse:return P[order],len(P)
    n=min(384,len(P))
    cand=order[:n]
    corrected=regression(t,P[cand],True)[0]
    order[:n]=cand[np.argsort(corrected,kind='stable')]
    return P[order],len(P)+4*n
def seed(t,P):
    _,_,_,u=regression(t,P,True)
    return physical(u,G[P],t['f'])
def block(t,P,width=192):
    rows=P[:min(width,len(P))]
    if not np.any(np.all(rows==t['i'][None],axis=1)):rows=np.vstack([rows,t['i']])
    _,residual,step,_=regression(t,rows,True)
    # PCA of the predicted weighted optical residual and the Tikhonov cost.
    H=t['activation']
    y=np.column_stack([residual@H['sqrt_H'],np.sqrt(H['regularizer'])*step])
    y-=y.mean(0)
    eig,u=np.linalg.eigh(y.T@y)
    pos=y@u[:,-2:]
    return rows,pos,float(np.sum(eig[-2:])/np.sum(eig))
def name(row):return str(int(row[0]))+'-'+str(int(row[1]))
class PairProblem(Problem):
    """Both materials form one categorical variable with an optical map."""
    def __init__(self,z,i,s,ids,eval_opts,rows):
        self.joint=None
        super().__init__(z,i,s,ids,eval_opts)
        self.by_pair={name(pair):pair for pair in rows}
        self.joint=Variable(name(i),selection=list(self.by_pair))
        self.glasses=[self.joint]
        self.variables=self.continuous+self.glasses
        self.update_optics()
        assert np.array_equal(self.i,i)
    def update_optics(self):
        if self.joint is None:return super().update_optics()
        self.z[self.coords]=[v.value for v in self.continuous]
        self.z[self.coords]*=self.scale[self.coords]
        self.i[:]=self.by_pair[self.joint.value]
def test(tag='d5gc_block'):
    from d5gc_target import transfer
    from d5gc_proposals import add_gc,pools,candidates
    out=[]
    for key in ('r3fit90172','r3fit90103','d5_bestApex'):
        t=key_data(key);t['key']=key
        group=pools(unique,t['i'],42345,48)
        P=candidates(t,group,5281,'shuffle')
        r,nr=load_frame(t)
        q=r['activation'];k=q['opt'];f=t['f']
        t0,old=add_gc(t)
        assert nr==old and np.max(abs(t0['goal']-r['goal']))<1.e-12
        L=G[P]
        z=physical(k,L,f)
        K,X,Y,M,h=existing(z,L)
        M=np.array(M)
        assert np.max(abs(M-t['M'][:,None]))<1.e-11
        S=observables(k,L,q['df'])
        # Direct matrix-agreement checks, independent of the ray Gram map.
        d0=color(K,X,Y,L,t['Z'])
        d1=np.vstack([S[:,4]-S[:,5],S[:,6]-S[:,7]])
        matrix_err=np.max(abs(np.asarray(d0)-d1))
        assert matrix_err<1.e-11
        diff=np.max(abs(np.sum(h,axis=0)-S[:,3]))
        assert diff<1.e-11
        jac=algebraic_jac(k,t['L'],q['df'],q['tol'])
        h=1.e-5*np.diag(q['tol'])
        L0=np.broadcast_to(t['L'],(6,2,3))
        num=(observables(k+h,L0,q['df'])-observables(k-h,L0,q['df'])).T*5.e4
        jacerr=np.max(abs(num-jac)/(1+abs(jac)))
        assert jacerr<2.e-8
        order,ct=ranking(r,P)
        rows,pos,fraction=block(r,order)
        best=regression(r,rows,True)[0]
        assert best.min()<=q['H'][0,0]+1.e-8
        data=dict(key=key,matrices=float(matrix_err),petzval=float(diff),jacobian=float(jacerr),
                  projected=float(best.min()),count=ct,fraction=fraction,categories=len(rows),
                  rank0=int(np.nonzero(np.all(order==t['i'][None],axis=1))[0][0])+1)
        out.append(data);print(data,flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])
