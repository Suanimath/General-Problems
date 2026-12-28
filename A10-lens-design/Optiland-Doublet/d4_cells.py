"""Optical partition search over *real* ordered achromat material pairs.

Each node optimizes a continuous relaxation by pricing the exact oriented
product of the two local catalogues. Bisection along a spectral direction
splits the *entire* node disjointly, even when only a few atoms are active.
This is a heuristic best-first walk. We do not call a local score a bound.
"""
from d4_joint import *
from d4_colour import fixed,unpack
from heapq import heappush,heappop

def compatible(A,B,sign):
    return (V[A,None]-V[B])*sign<0.

class Cell:
    def __init__(self,a,b,sign):
        self.sign=sign
        # Sort by directed Abbe number. j is legal iff j>=start_i.
        self.b=b[np.argsort(sign*V[b],kind='stable')]
        t=np.searchsorted(sign*V[self.b],sign*V[a],side='right')
        ok=t<len(b)
        self.a=a[ok];self.t=t[ok]
        self.count=int(np.sum(len(b)-self.t))
        self.calls=0
        if not self.count:return
        u=int(self.t.min())
        self.b=self.b[u:]
        self.t-=u
        self.lookup=(Hglass[self.a],Hglass[self.b])
    def run(self,x,grad,Q,keep=10):
        # When beta=0 the prices separate; a suffix minimum enforces
        # exact strict order in O(n + m) without a dense nm array.
        assert not np.any(Q)
        self.calls+=1
        h1,h2=self.lookup
        A=(h1-x[:3])@grad[:3];B=(h2-x[3:])@grad[3:]
        done=np.minimum.accumulate(B[::-1])[::-1]
        col=np.where(B==done,np.arange(len(B)),len(B))
        ix=np.minimum.accumulate(col[::-1])[::-1][self.t]
        val=A+B[ix]
        top=np.argsort(val,kind='stable')[:keep]
        return val[top],np.stack((self.a[top],self.b[ix[top]]),1)


    def children(self,n,U,mode):
        options=[]
        for k,ids in enumerate([self.a,self.b]):
            if len(ids)==1:continue
            h=Hglass[n.I[:,k]];m=n.w@h
            d=h-m
            L=U[3*k:3*k+3,3*k:3*k+3]
            c=(d@L).T@(n.w[:,None]*(d@L))
            q,u=np.linalg.eigh(c)
            ev=L@u[:,-1]
            Y=Hglass[ids]-m
            # Fallback when variance is zero: keep a radial neighbourhood
            # around a physical support point as a separate child.
            if mode=='radial' or q[-1]<1.e-10:
                t=np.linalg.norm(Y@L,axis=1)
                sel=np.argsort(t,kind='stable')
                t0=max(1,min(len(ids)-1,int(np.sum(t<=t.min()+1.e-8))))
                if mode=='radial':t0=max(t0,len(ids)//2)
                gain=q[-1]+1.e-13*len(ids)
            else:
                t=Y@ev;sel=np.argsort(t,kind='stable')
                t0=int(np.clip(np.sum(t<0.),1,len(ids)-1))
                gain=q[-1]
            if mode=='median':
                t0=len(ids)//2
            options.append((gain,k,t0,ids[sel]))
        if not options:return []
        _,k,i,h=max(options,key=lambda a:a[0])
        C=[]
        for y in (h[:i],h[i:]):
            a,b=(self.a,y) if k else (y,self.b)
            c=Cell(a,b,self.sign)
            if c.count:C.append(c)
        assert sum(c.count for c in C)==self.count
        return C

    def anchors(self,x,U):
        # Coarse physical start. For small cells, rank with the entire
        # cross term. For larger cells take nearest local neighbours.
        u,v=self.lookup
        a=np.sum(((u-x[:3])@U[:3,:3])**2,1)
        b=np.sum(((v-x[3:])@U[3:,3:])**2,1)

        m=np.minimum.accumulate(b[::-1])[::-1]
        row=np.argsort(a+m[self.t],kind='stable')[:19]
        col=np.argsort(b,kind='stable')[:17]
        # Ensure that at least one eligible partner is present per row.
        col=np.unique(np.r_[col,len(b)-1,self.t[row]])
        i,j=np.where(col[None,:]>=self.t[row,None])
        return np.stack((self.a[row[i]],self.b[col[j]]),1)

class Node:
    def __init__(self,x,I,w,c,path=''):
        self.x=x.copy();self.I=I;self.w=w;self.cell=c;self.path=path
        self.log=[];self.ok=False
    def solve(self,o,M,steps,warm=1.):
        # Exact feasibility in the local material simplex is retained at
        # each accepted step. Constraints are soft during proposal only.
        eta=5.
        lm=warm*1.e-5
        for it in range(steps):
            r,J,g,A=o.jets(self.x)
            val=float(.5*r@r+.5*eta**2*np.minimum(g,0.)@np.minimum(g,0.))
            accepted=False
            for retry in range(3):
                try:
                    d,u,S,trials,discovered=master(r,J,g,A,self.I,self.x[-6:],self.cell,M,0.,eta,lm,o.scale,cut=15)
                except (ArithmeticError,np.linalg.LinAlgError):lm*=8.;continue
                old={tuple(j):z for j,z in zip(self.I,self.w)}
                w=np.array([old.get(tuple(j),0.) for j in S])
                step=min(1.,.85/max(1.e-12,np.linalg.norm(d/o.scale)))
                for trial in range(7):
                    y=self.x+step*d
                    z=w+step*(u-w)
                    try:
                        u1,v1,_=o.trace(y)
                        actual=evaluate(None,y,M,z,S,u1,v1,eta,0.)
                    except ArithmeticError:actual=np.inf
                    if actual<val-2.e-13:accepted=True;break
                    step*=.5
                if accepted:break
                lm*=8.

            if not accepted:break
            keep=z>1.e-8
            self.I=S[keep];self.w=z[keep];self.w/=self.w.sum()
            self.x=y;self.x[-6:]=self.w@center(self.I)
            self.log.append([float(val),float(actual),step,trials[-1]['reduced_min']])
            lm=np.clip(lm*(.4 if step>.47 else 1.4),1.e-8,.03)
            if val-actual<4.e-9:break
        r,g,info=o.trace(self.x)
        self.score=float(r@r)
        self.slack=float(g.min())
        self.val=self.score+eta**2*float(np.minimum(g,0.)@np.minimum(g,0.))
        self.spread=float(self.w@wpairs(center(self.I)-self.x[-6:],M))
        self.ok=True
    def branch(self,node,o,M,U,path):
        # Project this parent's spectrum onto the child's hull. The primary
        # solve is small, with a new column only if a dual price is negative.
        h=self.x[-6:]
        anchors=node.anchors(h,U)
        nearest=anchors[np.argsort(wpairs(center(anchors)-h,M))[:7]]
        exists=np.isin(self.I[:,0],node.a)&np.isin(self.I[:,1],node.b)
        raw=np.unique(np.vstack((nearest,self.I[exists])),axis=0)
        if node.count==1:
            I=raw[:1];w=np.ones(1)
        else:
            d,w,I,_,_=master(np.zeros(6),np.linalg.cholesky(M).T,np.ones(1),np.zeros((1,6)),
                       raw,h,node,M,0.,1.,1.e-10,np.ones(6),cut=12)
            keep=w>1.e-7
            I=I[keep];w=w[keep];w/=w.sum()
        hh=w@center(I)
        x=self.x.copy();x[-6:]=hh
        if np.linalg.norm(hh-h)>1.e-10:
            H,T=o.physical(self.x)
            y=fixed(*unpack(H,T),o.physical(x)[1])
            y[7]=H[7]

            best=np.inf;backup=x.copy()
            for t in (1.,.5,.0):
                v=x.copy()
                v[:-6]+=t*(y[o.f]-x[:-6])
                try:
                    r,g,_=o.trace(v)
                    cost=r@r+25.*np.minimum(g,0.)@np.minimum(g,0.)
                except ArithmeticError:continue
                if cost<best:best=cost;backup=v
            x=backup
        return Node(x,I,w,node,path)

def test(dst='d4Cell'):
    rng=np.random.default_rng(64982)
    out=[]
    for sign in [1,-1]:
        for j in range(18):
            a=rng.choice(unique,int(rng.integers(1,170)),replace=False)
            b=rng.choice(unique,int(rng.integers(1,190)),replace=False)
            k=Cell(a,b,sign)
            live=compatible(a,b,sign)
            assert live.sum()==k.count
            if not k.count:continue
            x=rng.normal(size=6);grad=rng.normal(size=6)
            cost,op=k.run(x,grad,np.zeros((6,6)))
            i,j=np.where(live)
            D=center(np.stack((a[i],b[j]),1))-x
            err=abs(cost.min()-(D@grad).min())
            assert err<1.e-11 and np.all((V[op[:,1]]-V[op[:,0]])*sign>0.)
            out.append([sign,k.count,float(err)])
    print('tested',len(out),max(q[-1]for q in out))
    P.joinpath(dst+'_suffix.json').write_text(json.dumps(out))


def search(src='r3limit',dst='d4CellR',mode='active',limit='64',steps='7',amin='.42'):
    o=Optics(src,float(amin),1.e-5,3,8)
    M=o.metric(o.x0)
    U=np.linalg.cholesky(block_diag(M[:3,:3],M[3:,3:]))
    root=Node(o.x0.copy(),np.array([o.i]),np.ones(1),Cell(unique,unique,o.order))
    archive=[];fails=[];starts={};Q=[];t0=time.monotonic()
    def enqueue(n):
        neval=o.calls
        n.solve(o,M,int(steps)*(3 if not n.path else 1))
        # Price the nearest full optical metric among the cell anchors.
        h=n.x[-6:]
        I=np.unique(np.vstack((n.I,n.cell.anchors(h,U))),axis=0)
        cost=wpairs(center(I)-h,M)
        ix=np.argsort(cost,kind='stable')
        delta=float(cost[ix[0]])
        # Continuous fit, plus a small leaf incentive. No branch is
        # certified impossible on the basis of this priority.
        z=n.val+.00011*min(delta,.6)
        high=float('inf')
        try:
            r,g,_=o.trace(n.x,True)
            high=float(r@r)
        except ArithmeticError:pass
        row=dict(path=n.path,rank=z,score=n.score,slack=n.slack,fine=high if np.isfinite(high)else None,
              spread=n.spread,nearest=delta,price_calls=n.cell.calls,traces=o.calls-neval,I=n.I.tolist(),w=n.w.tolist(),
              coordinates=n.x.tolist(),log=n.log,count=n.cell.count)
        index=len(archive);archive.append(row)
        name=tuple(I[ix[0]])
        for j in np.unique(np.r_[ix[:9],np.where(np.isin(I[:,0],n.I[:,0])&np.isin(I[:,1],n.I[:,1]))[0]]):
            code=tuple(I[j])
            key=n.val+.014*float(cost[j])
            if code not in starts or key<starts[code][0]:
                starts[code]=(key,n.x.copy(),index,float(cost[j]))

        if len(archive)%12==1 or n.cell.count==1:
            print(dst,len(archive),n.path,n.cell.count,len(starts),[names[i] for i in name],high,delta,
                  o.calls,round(time.monotonic()-t0,1),flush=True)
        if n.cell.count>1:heappush(Q,(z,index,n))
    enqueue(root)
    while Q and len(archive)+len(fails)<int(limit):
        _,idx,parent=heappop(Q)
        for j,c in enumerate(parent.cell.children(parent,U,mode)):
            path=parent.path+str(j)
            try:
                node=parent.branch(c,o,M,U,path)
                enqueue(node)
            except (ArithmeticError,np.linalg.LinAlgError,ValueError) as ex:
                fails.append(dict(path=path,count=c.count,error=str(ex)))
    retained=sum(n.cell.count for _,_,n in Q)
    leaves=sum(1 for row in archive if row['count']==1)
    assert retained+leaves+sum(t['count']for t in fails)==root.cell.count
    record=dict(tag=src,direction=o.order,rule=mode,M=M.tolist(),steps=int(steps),traces=o.calls,price_calls=sum(q['price_calls']for q in archive),
              active=retained,leaves=leaves,failures=fails,elapsed=time.monotonic()-t0,records=archive)
    P.joinpath(dst+'_tree.json').write_text(json.dumps(record,allow_nan=False)+'\n')
    order=sorted(starts,key=lambda code:starts[code][0])
    data=[]
    for k in order:
        rank,x,tag,dist=starts[k]
        H,T=o.physical(x)
        y=fixed(*unpack(H,T),G[list(k)])
        y[7]=H[7]
        data.append((y,H,rank,tag,dist))
    Z,R,Y,T,D=map(np.array,zip(*data))
    np.savez('models/'+dst+'.npz',src=src,z=Z,raw=R,cost=Y,idx=T,distance=D,
       I=np.array(order),s=np.full(len(order),o.s),amin=float(amin))
    print(dst,mode,len(archive),len(starts),leaves,len(fails),o.calls,record['price_calls'],record['elapsed'])


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

