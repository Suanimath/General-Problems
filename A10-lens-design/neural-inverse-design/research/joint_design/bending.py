"""J11. All regular sign branches of a four-refraction block at fixed transfer.

Equations are in transverse optical momentum. A 2 by 2 ray matrix of
determinant one is repeated on the two transverse axes. The endpoints are
the planes just before and just after the curved surfaces, possibly padded
by prescribed translations. Internal planar faces change the reduced gaps.
"""
from joint_search import *
from dataclasses import dataclass

def T(t):return np.array([[1.,t],[0.,1.]])
def K(p):return np.array([[1.,0.],[-p,1.]])
def four(power,gap):
    z=K(power[0])
    for h,p in zip(gap,power[1:]):z=K(p)@T(h)@z
    return z

def layout(x,half):
    c,d,n=parameters(x[:25])
    k=CURVED[half*4:(half+1)*4]
    inc=np.diff(np.r_[1.,n])[k]
    t=d/n
    gap=np.array([t[i:j].sum() for i,j in zip(k[:-1],k[1:])])
    pre,post=(0.,t[4]) if not half else (t[5],t[10])
    H=T(post)@four(c[k]*inc,gap)@T(pre)
    return H,inc,gap,pre,post

def sign_id(x):return ''.join('+' if a>0 else '-' for a in x)
@dataclass
class Interval:
    low: float
    high: float
    signs: str
    def length(self):return self.high-self.low

class Bend:
    def __init__(self,z,half,target=None):
        self.z=z
        self.half=half
        self.slice=slice(4*half,4*half+4)
        H,v,gap,u,vv=layout(z,half)
        self.target=H if target is None else target
        self.inc=v
        self.gap=gap
        self.pre,self.post=u,vv
        self.block=T(-vv)@self.target@T(-u)
        a,b,c=gap
        (A,B),(C,D)=self.block
        require(min(abs(v))>1.e-8 and abs(B)>1.e-8 and min(gap)>0.,'nonregular block')
        # Row-wise power p_i = alpha_i / u + beta_i + gamma_i * u.
        # u = a+b-a*b*p_2, the B entry of the early two translations.
        self.map=np.array([[-b/a-c/B,1./a-A/B,0.],
                [0.,1./a+1./b,-1./(a*b)],
                [-a/b-B/c,1./c+1./b,0.],
                [0.,1./c-D/B,-1./(c*B)]])*100./v[:,None]
        self.hi=limits(np.ones(8))[1][self.slice]
        self.anchor=self.parameter(z[self.slice][1])
        # Include poles only when they are strictly inside the range.
        self.u_bounds=np.sort([self.parameter(v) for v in (-self.hi[1],self.hi[1])])
        self.regular_only=(self.u_bounds[0]>0. or self.u_bounds[1]<0.)
    def parameter(self,x2):
        a,b,c=self.gap
        return a+b-a*b*x2*self.inc[1]/100.
    def curved(self,u):
        v=np.asarray(u)
        return self.map[:,0]/v[...,None]+self.map[:,1]+self.map[:,2]*v[...,None]
    def at(self,u):
        v=self.z.copy();v[self.slice]=self.curved(u)
        return v
    def feasible(self,x,tol=1.e-11):
        return bool((abs(x)<=self.hi+tol).all() and (abs(x)>=.2-tol).all())
    def intervals(self):
        """All regular intervals, including any legal isolated boundaries."""
        lo,hi=self.u_bounds
        cuts=[lo,hi]
        if lo<0<hi:cuts.append(0.)
        for (a,b,c),v in zip(self.map,self.hi):
            for h in (-v,-.2,.2,v):
                if a!=0. and h!=b:t=a/(h-b)
                elif c!=0.:t=(h-b)/c
                else:continue
                if lo<t<hi:cuts.append(t)
        cuts=np.unique(cuts)
        result=[]
        for p,q in zip(cuts[:-1],cuts[1:]):
            t=.5*(p+q)
            if abs(t)>1.e-12 and self.feasible(self.curved(t),1.e-12):
                result.append(Interval(p,q,sign_id(self.curved(t))))
        for p in cuts:
            if abs(p)>1.e-12 and self.feasible(self.curved(p)) and all(not (a.low<=p<=a.high) for a in result):
                result.append(Interval(p,p,sign_id(self.curved(p))))
        merged=[]
        for r in sorted(result,key=lambda a:a.low):
            if merged and merged[-1].signs==r.signs and merged[-1].high==r.low:
                merged[-1].high=r.high
            else:merged.append(r)
        return merged

def transfer_error(x,s):
    return float(np.max(abs(layout(x,s.half)[0]-s.target)))
def branch_report(z):
    info=[]
    for h in (0,1):
        b=Bend(z,h);s=b.intervals()
        samples=np.linspace(*b.u_bounds,5001)
        q=b.curved(samples)
        valid=(np.min(abs(q),axis=1)>=.2-1.e-11)&(np.max(abs(q)-b.hi,axis=1)<=1.e-11)
        pred=np.zeros(len(samples),bool)
        errors=[]
        for r in s:
            pred|=(samples>=r.low-1.e-12)&(samples<=r.high+1.e-12)
            errors.extend(transfer_error(b.at(u),b) for u in np.linspace(r.low,r.high,7))
        mismatch=int(np.sum(pred!=valid))
        info.append(dict(input_signs=sign_id(z[b.slice]),u_bounds=b.u_bounds,u=b.anchor,regular=b.regular_only,
          intervals=[r.__dict__ for r in s],input_error=max(abs(b.curved(b.anchor)-z[b.slice])),
          matrix_error=max(errors),sample_mismatch=mismatch))
    return info
def run():
    root=DATA/'J11';guard=Guard(root)
    cases=[spectrum(pack(PAPER,indices(PAPER_G)[1]),PAPER_G)]
    for j in range(7):cases.append(np.array(read(DATA/f'J07/trial_{j}.json')['rounded']['z']))
    cases.append(np.array(read(DATA/'J10/rounded_3_linear_warm.json')['fit']['z']))
    out=[]
    for j,z in enumerate(cases):
        v=branch_report(z)
        print(j,[[(r['signs'],round(r['high']-r['low'],5)) for r in t['intervals']] for t in v],max(t['matrix_error'] for t in v),flush=True)
        out.append(dict(z=z,blocks=v))
        save(root/'branches.json',out)
        for t in v:
            require(t['regular'] and t['sample_mismatch']==0 and t['matrix_error']<1.e-9 and t['input_error']<1.e-8,'atlas verification')
        guard.tick(j+1,len(cases))
if __name__=='__main__':run()

