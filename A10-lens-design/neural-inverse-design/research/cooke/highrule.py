"""Generic C07 uniform disk certificates in monomials, independent of the fit basis."""
import numpy as np
from scipy.linalg import qr
from flint import arb as A,arb_mat as M,ctx
from common import Guard,BASE,save,read
from disk import disk,asfloat,nodes
from cubic_bound import must,norm
from time import perf_counter
import json
folder=BASE/'data/C07'
def display(x,d=116):
    return x.mid().str(d,radius=False)
class MomentSystem:
    """Parameters: s values, t=y^2 for nonzero orbits (or y for free nodes), weights."""
    def __init__(self,d,n,k,paired,measure=disk):
        self.d,self.n,self.k,self.paired=d,n,k,paired
        step=2 if paired else 1
        self.orders=[(i,j//step) for j in range(0,d+1,step) for i in range(d+1-j)]
        self.measure=measure
        self.mu=[A(measure(i,step*j)) for i,j in self.orders]
        self.ndim=3*n-k
    def split(self,x):
        return x[:self.n],[A(0)]*self.k+x[self.n:-self.n],x[-self.n:]
    def feasible(self,x):
        s,u,w=self.split(x)
        must(all(v>0 and v<1 for v in s),'radial boundary')
        must(all(v>0 and v<1 for v in w),'weight')
        if self.paired:
            must(all(v>0 for v in u[self.k:]),'positive second coordinate')
            must(all(v<h for h,v in zip(s,u)),'admissible angle')
        else:
            must(all(v*v<h for h,v in zip(s,u)),'signed angle')
    def real_grid(self,x):
        s,u,w=self.split([float(v) for v in x])
        u=[float(v) for v in u]
        if self.paired:return nodes(zip(s,u,w))
        return np.array([[np.sqrt(a-b*b),b,c] for a,b,c in zip(s,u,w)])
    def __call__(self,x,active=None):
        s,v,w=self.split(x)
        columns=list(range(self.ndim)) if active is None else active
        sp=[[a**j if j else A(1) for a in s] for j in range(self.d+1)]
        vp=[[a**j if j else A(1) for a in v] for j in range(self.d+1)]
        vals=[];rows=[]
        for (i,j),target in zip(self.orders,self.mu):
            poly=[a*b for a,b in zip(sp[i],vp[j])]
            vals.append([sum(p*q for p,q in zip(poly,w))-target])
            ds=[i*h*a*b for h,a,b in zip(w,sp[i-1],vp[j])] if i else [A(0)]*self.n
            du=[j*h*a*b for h,a,b in zip(w,sp[i],vp[j-1])] if j else [A(0)]*self.n
            row=ds+du[self.k:]+poly
            rows.append([row[c] for c in columns])
        return M(vals),M(rows)
    def center(self,x):
        x=[A(str(v)) for v in x]
        residual,J=self(x)
        size=len(self.orders)
        must(size<=self.ndim,'overdetermined')
        if size==self.ndim: active=list(range(size))
        else:
            D=np.array([[float(u) for u in row] for row in J.tolist()])
            active=sorted(map(int,qr(D,mode='economic',pivoting=True)[2][:size]))
        for _ in range(8):
            F,H=self(x,active)
            u=H.solve(F)
            for i,c in enumerate(active):
                x[c]=(x[c]-u[i,0]).mid()
            if norm(u)<A('1e-125'):break
        return [display(v) for v in x],active
    def certify(self,center,active,rad='1e-50'):
        n=len(self.orders)
        must(len(center)==self.ndim and len(active)==len(set(active))==n and
             all(0<=c<self.ndim for c in active),'shape')
        x=[A(a) for a in center]
        box=[A(a,rad) if i in active else A(a) for i,a in enumerate(center)]
        self.feasible(box)
        I=M([[int(i==j) for j in range(n)] for i in range(n)])
        F,H=self(x,active)
        K=H.inv()
        DH=self(box,active)[1]
        eta=norm(K*F); q=norm(I-K*DH)
        ratio=(eta/A(rad)+q).upper()
        must(eta.is_finite() and q.is_finite() and ratio<1,'inclusion or contraction')
        xyw=self.real_grid(center)
        X,Y,P=xyw.T
        S=X*X+Y*Y
        err=max(abs(P@(S**i*Y**j)-asfloat(self.measure(i,j))) for j in range(self.d+1) for i in range(self.d+1-j))
        return dict(d=self.d,n=self.n,k=self.k,paired=self.paired,xyw=xyw,rays=len(P),precision=ctx.prec,
          center=center,active=active,radius=rad,eta=eta.str(10),q=q.str(10),ratio=ratio.str(10),max_float_error=err)

def use(seed,measure=disk):
    x=read(seed)
    paired='t' in x
    k=x.get('k',0)
    m=MomentSystem(x['d'],x['n'],k,paired,measure)
    initial=x['radial']+(x['t'][k:] if paired else x['y'])+x['weight']
    center,active=m.center(initial)
    return m.certify(center,active)

def run():
    ctx.prec=576
    guard=Guard(folder/'cert')
    choices={}
    for name in ['orthofits','asymfits','fits']:
        for f in sorted((folder/name).glob('*.json')):
            data=read(f)
            if data['kind']!='disk' or data['err']>=1.e-12 or data['d']==5:continue
            ray=(data['n']*2-data['k'] if 't' in data else data['n'])
            choices.setdefault(data['d'],[]).append((ray,int('y' in data),data.get('k',0),str(f.relative_to(folder))))
    stats=[]
    for i,d in enumerate(sorted(choices)):
        location=folder/f'cert/d{d:02}.json'
        if not location.exists():
            attempts=[]
            t=perf_counter()
            result=None
            for ray,_,_,name in sorted(choices[d]):
                try:
                    result=use(folder/name)
                except (ArithmeticError,ValueError,ZeroDivisionError) as e:
                    attempts.append(dict(seed=name,issue=str(e)))
                    continue
                else:break
            save(location,dict(d=d,seed=name,certificate=result,seconds=perf_counter()-t,failed=attempts))
        r=read(location)
        z=r['certificate']
        print(d,z['rays'] if z else '-',round(r['seconds'],3),z['ratio'] if z else r['failed'],flush=True)
        stats.append(dict(d=d,verified=z is not None,rays=z['rays'] if z else None,
                          seconds=r['seconds'],float_error=z['max_float_error'] if z else None))
        guard.tick(i+1,len(choices),True)
    save(folder/'cert/summary.json',stats)
if __name__=='__main__':run()
