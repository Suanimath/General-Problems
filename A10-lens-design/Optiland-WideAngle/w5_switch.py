"""Piecewise-quadratic catalogue search including contact and activity changes.

The working-set quadratics are only candidate generators. For each resulting
glass tuple solve the full inequality QP, record all four KKT checks, and use
only feasible corrections in optical replay. This is not a global certificate.
"""
from w5_global import host
from w5_project import *
from scipy.linalg import cholesky,solve_triangular
from collections import defaultdict
import warnings
class Bundle:
    def __init__(self,M,pt,slots,ridge):
        r,J,self.g,A,self.s=pt;R=J[:,M.var];T=J[:,spline(None,slots)]
        K=.25*(R.T@R)+np.diag(ridge/M.sc**2)
        V=.25*R.T@np.column_stack((r,T))
        Q=.25*T.T@T
        self.c=V;self.K=K;self.H=Q;self.t=.25*r@T
        self.L=cholesky(K,lower=True)
        self.f=solve_triangular(self.L,-V,lower=True)
        self.D=A[:,M.var];self.E=A[:,spline(None,slots)]
        self.U=solve_triangular(self.L,self.D.T,lower=True).T
        self.b=np.column_stack((self.g,self.E))+self.U@self.f
        self.scale=np.maximum(1.e-12,np.linalg.norm(self.U,axis=1))
        self.Z=self.U/self.scale[:,None]
        self.gram=self.Z@self.Z.T
        self.T=.25*T.T@T-self.f[:,1:].T@self.f[:,1:]
        self.lin=self.t-self.f[:,0]@self.f[:,1:]
        self.a0=self.s-.5*self.f[:,0]@self.f[:,0]
        self.sc=M.sc;self.calls=0
    def patch(self,S):
        # The normalized dual solves (Z_S Z_S^T) nu = -b_S, and
        # f_S = f + ||Z_S^T nu||^2/2, including the offset.
        w=np.asarray(S,int)
        Q=self.gram[np.ix_(w,w)]
        N=-self.b[w]/self.scale[w,None]
        if len(w):
            G=solve(Q,N,assume_a='pos')
            P=N.T@G
            err=np.max(abs(G.T@Q@G-P))
        else:P=np.zeros((self.T.shape[0]+1,)*2);err=0.
        sym=max(np.max(abs(P-P.T)),np.max(abs(self.T-self.T.T)))
        if max(err,sym)>1.e-7:raise ArithmeticError('patch residue')
        return self.a0+.5*P[0,0],self.lin+P[0,1:],self.T+P[1:,1:],float(err),float(sym)
    def dual(self,d,S=()):
        # A fixed, nonnegative dual vector gives a global lower model
        # for this local QP with *all* inequalities present.
        mu=d
        assert min(mu)>=0
        h=-mu@self.b;w=mu@self.U
        return self.a0+h[0]-.5*w@w,self.lin+h[1:],self.T
    def row(self,d):
        self.calls+=1
        c=self.c[:,0]+self.c[:,1:]@d;b=self.g+self.E@d
        x,p,info=qp(self.K,c,b,self.D,eps=1.e-12,report=True)
        value=self.s+self.t@d+.5*(d@self.H@d)+x@c+.5*x@self.K@x
        S=tuple(int(i) for i in np.flatnonzero(p>1.e-11))
        valid=(info['minimum']> -1.e-7 and info['stationarity']<1.e-7 and info['dual_min']>=0.
           and info['complementarity']<1.e-8)
        gap=float(value-self.at(self.dual(p),d))
        if abs(gap)>1.e-8 or not np.isfinite(value):valid=False
        meta=dict(**info,dualgap=gap,valid=bool(valid),active=S,pred=float(value),
                  size=float(max(abs(x)/self.sc)))
        return value,x,p,meta
    @staticmethod
    def at(q,d):
        a,b,C=q[:3];return a+d@b+.5*d@C@d


def oracle(y,free,tab,use,model,k,full3=True,width=42):
    # Fixed active-set min / lower bound. The three-site case returns
    # at most one minimum on each fibre over its first two coordinates.
    base,b,Q=model[:3]
    t=time.process_time();ns=len(free)
    d,V=columns(free,tab,use,b,Q,y)
    if ns==1:
        price=V[0];idx=np.argsort(price)[:k];I=idx[:,None]
        cost=price[idx];info=dict(engine='full1',count=len(price))
    elif ns==2:
        price=V[0,:,None]+V[1,None,:]+(d[0]@Q[:6,6:])@d[1].T
        idx=np.argpartition(price.ravel(),k)[:k]
        idx=idx[np.argsort(price.ravel()[idx])]
        cost=price.ravel()[idx];I=np.column_stack(np.unravel_index(idx,price.shape))
        info=dict(engine='full2',count=int(price.size))
    elif ns==3 and full3:
        I,cost,info=host(d,V,Q,b,k)
    else:
        picks=choices(y,free,tab,use,d,V,b,Q,[width]*ns)
        winners,n=exact(d,V,Q,picks,k)
        I=np.stack([x[1]for x in winners]);cost=np.array([x[0]for x in winners])
        info=dict(engine='restricted'+str(ns),count=n)
    return use[I],cost+base,dict(info,minimum=float(cost[0]+base),cpu=time.process_time()-t)

def search(start,tag,ridges='.00000045,.000003',grid='256',quota='64',patches='5',width='0',seed='-'):
    timer=time.monotonic();cpu=time.process_time();hist=w5_stats.read()
    ref,y,I,free=load_branch(start)
    q=int(quota);limit=int(patches);w=int(width)
    assert 0<len(free)<=5 and (w or len(free)<=3)
    assert not Path('models/'+tag+'.npz').exists()
    M=Model(ref,(),(),300,n=6,m=8,disk=int(grid),ds=.125)
    pt=M.evaluate(y); assert pt is not None
    tab,use=catalogue();z=spline(y,free)
    orig=spec(y,I)-y;orig[z]=0.
    assert np.max(abs(orig))<1.e-8
    print('anchor',start,pt[4],min(pt[2]),free,flush=True)
    rows={};record=[]
    for ridge in map(float,ridges.split(',')):
        model=Bundle(M,pt,free,ridge)
        J0=model.row(np.zeros(len(z)))
        old=J0[3]['active']
        pool={};seen=set();todo={old:0.}
        patches_done=[]
        def add(glass,gen,price):
            J=I.copy();J[list(free)]=glass
            kk=tuple(int(u) for u in J)
            if kk in pool or np.array_equal(G[J[2]],G[J[3]]):return
            delta=spec(y,J)-y
            val,x,p,meta=model.row(delta[z])
            meta.update(estimated=float(price),origin=gen,ridge=ridge)
            new=y+delta;new[M.var]+=x
            pool[kk]=(val,new,meta,p)
            if not meta['valid']:return
            S=meta['active']
            if S not in seen:todo[S]=min(todo.get(S,1.),val)
            if kk not in rows or val<rows[kk][0]:rows[kk]=pool[kk]
        if seed!='-':
            prev=np.load('models/'+seed+'.npz')
            for J in prev['I'][:q]:add(J[list(free)],'seed',1.)


        for it in range(limit+1):
            if it==limit or not todo:
                if len(free)>2 or w:break
                valid=[v for v in pool.values()if v[2]['valid']]
                if not valid:break
                pm=min(valid,key=lambda a:a[0])[3]
                how='dual';A=model.dual(pm);S=()
            else:
                S=min(todo,key=todo.get);seen.add(S);del todo[S]
                how='fixed' if S==old else 'switch'
                try:A=model.patch(S)
                except (ArithmeticError,np.linalg.LinAlgError):continue
            try:xs,cost,info=oracle(y,free,tab,use,A,q,not w,w)
            except np.linalg.LinAlgError:continue
            before=len(pool)
            for J,value in zip(xs,cost):add(J,how+str(it),value)
            fit=[v for v in pool.values()if v[2]['valid']]
            if not fit:break
            champion=min(fit,key=lambda a:a[0])
            report=dict(active=S,kind=how,seen=len(pool),new=len(pool)-before,valid=len(fit),
                best=champion[0],top_active=champion[2]['active'],solver=info)
            patches_done.append(report)
            print(tag,ridge,it,how,'proxy',info['minimum'],'fullQP',champion[0],len(fit),'/',len(pool),flush=True)
            if how=='dual':break
        record.append(dict(ridge=ridge,patterns=patches_done,calls=model.calls,
               failed=sum(not v[2]['valid']for v in pool.values())))
    ordered=sorted(rows.items(),key=lambda r:r[1][0])
    if not ordered:raise RuntimeError('no feasible linearized point')
    for k,v in ordered[:5]:
        print([names[i] for i in k],v[0],v[2]['size'],v[2]['active'],flush=True)
    body=dict(src=start,free=free,count=len(ordered),anchor=pt[4],grid=int(grid),
        record=record,stats=stat(timer,cpu,hist,M),results=[v[2] for k,v in ordered])
    Path('runs/'+tag+'.json').write_text(json.dumps(body,allow_nan=False,indent=1)+'\n')
    np.savez('models/'+tag+'.npz',ref=ref,src=start,x0=y,I=np.array([k for k,v in ordered]),
        Y=np.stack([v[1]for k,v in ordered]),cost=np.array([v[0] for k,v in ordered]))
if __name__=='__main__':
    print(w5_stats.install(),flush=True);search(*sys.argv[1:])
