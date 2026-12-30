"""Keep the projective direction of the finite spot moments during a
joint material change or fix all six. An exact small linear least-squares
solve is followed by actual catalogue pricing and constrained ray retuning.
"""
from d5_caustic import *
import os
SX=np.array([.32,.67,.4,.44,.44,.48])
SM=np.array([.085,.32,.008])
def transform(L):
    f,n,c=L.T
    return np.column_stack([n,np.log((n-1)/(f-c)),(n-c)/(f-c)])/SM
def glass(M):
    n,v,s=(M*SM).T
    d=(n-1)*np.exp(-v)
    return np.column_stack([n+(1-s)*d,n,n-s*d])

class Lift:
    def __init__(self,key,anchor,n=6,m=16):
        self.key=key;self.beam=b=Lens(key,n,m)
        self.x=point(anchor,b.i);self.G=transform(b.L)
        self.v=b.val(self.x)
        self.opt=b.H[:6]
        self.J=b.jac(self.x)*SX
        g=b.L
        try:
            cols=[]
            for w in np.eye(6):
                b.L=glass(self.G+1.e-19j*w.reshape(2,3))
                cols.append(b.val(self.x).imag*1.e19)
            self.A=np.stack(cols,axis=1)
        finally:b.L=g
        self.output=self.opt@self.v
        self.check=b.to_native(self.x)
        assert norm(self.check[:6]-anchor[:6])<1.e-9
    def solve(self,mode='radial',regular=.002,gprior=.003,level=1.):
        # delta geometry = B[:,0] + B[:,1:] @ h
        c=self.opt
        if mode=='radial':D=row_space(self.output)@c
        elif mode=='weak':D=np.linalg.svd(c@self.J)[0][:,:5].T@c
        elif mode=='fixed':D=c
        elif mode=='field':D=c[:4]
        elif mode=='free':D=c[:0]
        else:raise ValueError(mode)
        R=np.column_stack((self.v,self.A))
        Q=np.vstack([self.J,regular*np.eye(6)])
        r=np.vstack([R,np.zeros((6,7))])
        T=D@self.J
        V=D@R;V[:,0]*=1.-level
        if len(T):
            # Particular solution plus an orthonormal null basis. No
            # inversion of the Jacobian in the discarded direction.
            l,s,w=np.linalg.svd(T,full_matrices=True)
            assert min(s)>1.e-9,s
            N=w[len(T):].T
            P=-w[:len(T)].T@((l.T@V)/s[:,None])
        else:P=np.zeros((6,7));N=np.eye(6)
        B=P-N@np.linalg.lstsq(Q@N,Q@P+r,rcond=1.e-13)[0]
        F=Q@B+r
        C=F.T@F
        C[1:,1:]+=gprior**2*np.eye(6)
        err=np.max(abs(T@B+V),initial=0.)
        normal=np.max(abs((Q@N).T@F),initial=0.)
        assert err<1.e-7 and normal<1.e-7,(err,normal)
        return B,C,dict(rank=len(D),eq_error=float(err),null_residual=float(normal),shift=level,base=float(self.v@self.v),
            projection=float(self.output@self.output),condition=float(np.linalg.cond(T)) if len(T) else None)
    def apply(self,ids,B,restrict=2.):
        h=(transform(G[ids])-self.G).ravel()
        d=B[:,0]+B[:,1:]@h
        net=self.x+SX*d*min(1.,restrict/max(1.e-12,norm(d)))
        net[4]=max(net[4],1.e-4)
        g=self.beam.L
        try:
            self.beam.L=G[ids]
            x=self.beam.to_native(net)
            x[8]=min(.99999,x[8])
            x[3:6]=np.maximum(x[3:6],[.200001,.00001,.200001])
            if self.beam.s==10:x[0]=max(x[0],.0001)
        finally:self.beam.L=g
        return x,norm(d)

def price(lift,Q,top=160,device='cpu'):
    xp=np
    if device=='gpu':
        import cupy as xp
        from duty import pace
        pace(xp)
    mat=xp.asarray(transform(G[unique]))
    a,b=[mat-xp.asarray(h)for h in lift.G]
    C=xp.asarray(Q)
    A=xp.column_stack((xp.ones(len(a)),a))
    d=xp.sum((A@C[:4,:4])*A,axis=1)
    e=xp.sum((b@C[4:,4:])*b,axis=1)
    total=(2*(A@C[:4,4:]))@b.T+d[:,None]+e
    va=xp.asarray(V[unique])
    pair=lift.beam.i
    good=va[:,None]<va if V[pair[0]]<V[pair[1]] else va[:,None]>va
    total=xp.where(good,total,xp.inf)
    if device=='gpu':pace(xp)
    k=xp.argpartition(total.ravel(),top)[:top]
    val=total.ravel()[k]
    if device=='gpu':
        k=k.get();val=val.get()
    j=np.lexsort((k,val))
    return unique[np.array(np.divmod(k[j],len(a))).T],val[j]

def generate(dst='d5_lift',src='d5_caustic',count='112',modes='radial,free,fixed,weak,field',cases='reference,fold,same_six,near,far'):
    t0=time.monotonic();limit=int(count)
    device=os.getenv('DEVICE_RMS','cpu')
    records=json.load(open('runs/'+src+'.json'))[-1]
    key=records['key'];seed,I0,slot=load(key)
    ss=[];report=[];meta=[]
    for k,name in enumerate(cases.split(',')):
        ref=np.array(records[name]['z'])
        o=Lift(key,ref)
        for h,mode in enumerate(modes.split(',')):
            if name=='fold' and mode=='fixed':continue
            B,Q,state=o.solve(mode,.002,.002)
            ids,v=price(o,Q,limit+1,device=device)
            # Hold the original pair out of the replacement comparison.
            ok=np.flatnonzero(np.any(ids!=I0,axis=1))[:limit]
            X=[];ii=[];dists=[];predicted=[]
            for j in ok:
                d=ids[j];x,t=o.apply(d,B)
                X.append(x);ii.append(d);dists.append(t)
                z=np.r_[1.,(transform(G[d])-o.G).ravel()]
                predicted.append(z@Q@z)
            maxerr=float(np.max(abs(v[ok]-predicted)))
            assert maxerr<1.e-7
            X=np.array(X);ii=np.array(ii);gidx=100*k+h
            group=dict(**state,id=gidx,mode=mode,key=name,pair=[names[a]for a in ii[0]],first=predicted[0],
                    max_direct_error=maxerr,count=len(X),median_shift=float(np.median(dists)))
            report.append(group)
            ss.append((X,ii,np.full(len(X),slot),np.full(len(X),gidx),np.column_stack([predicted,dists])))
            print(name,mode,group['pair'],round(predicted[0],7),round(group['median_shift'],3),flush=True)
    X,I,S,groups,values=map(np.concatenate,zip(*ss))
    np.savez('models/'+dst+'.npz',z=X,I=I,s=S,group=groups,R=values)
    info=dict(key=key,source=src,pricing=device,groups=report,n=len(X),n_unique=len(np.unique(I,axis=0)),elapsed=time.monotonic()-t0)
    Path('runs/'+dst+'.json').write_text(json.dumps(info,indent=1)+'\n')

if __name__=='__main__':generate(*sys.argv[1:])
