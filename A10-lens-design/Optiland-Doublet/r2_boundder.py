"""Mean-value refinement of arbitrary-sensor bounds for the few unresolved swaps."""
from r2_materialbound import (bracket,Q,box,I,grid,REF,IREF,G,GREF,THICK,mechanical,
                   sorted_glass,prelim,content,ray,names,metric,PathCheck,RADII)
from r2_path import sine_cosine,down,up
from pathlib import Path
import numpy as np
import json,time,sys


class D:
    def __init__(self,x,h=0.):self.x,self.h=box(x),box(h)
    def __add__(self,y):
        if isinstance(y,D):return D(self.x+y.x,self.h+y.h)
        return D(self.x+y,self.h)
    __radd__=__add__
    def __neg__(self):return D(-self.x,-self.h)
    def __sub__(self,y):return self+(-y)
    def __rsub__(self,y):return -self+y
    def __mul__(self,y):
        if isinstance(y,D):return D(self.x*y.x,self.h*y.x+self.x*y.h)
        return D(self.x*y,self.h*y)
    __rmul__=__mul__
    def inv(self):
        r=self.x.reciprocal()
        return D(r,-self.h*r.square())
    def __truediv__(self,y):
        if isinstance(y,D):return self*y.inv()
        return self*box(y).reciprocal()
    def sq(self):return D(self.x.square(),self.h*self.x*2.)
    def root(self):
        v=self.x.root()
        return D(v,self.h/(2.*v))
    def total(self):
        return D(self.x.total(),reduce(self.h))


def reduce(v):
    assert v.l.ndim==3 and v.l.shape[0]==7
    a,b=v.l.reshape(7,-1),v.h.reshape(7,-1)
    while a.shape[1]>1:
        if a.shape[1]%2:
            a=np.column_stack([a,np.zeros(7)]);b=np.column_stack([b,np.zeros(7)])
        a=down(a[:,0::2]+a[:,1::2]);b=up(b[:,0::2]+b[:,1::2])
    return I(a[:,:,None],b[:,:,None])


def reference(i,comp,origin=None,store=None):
    n,m=map(box,G[i])
    trace=PathCheck(REF,RADII[3],THICK[3])
    trace.n[1]=n[:,None];trace.n[3]=m[:,None]
    c,t=mechanical(n[1],m[1],bracket(Q(0)),comp)
    if origin is None:origin=THICK[3]
    trace.c=c;trace.t=t+[box(origin)]
    trace.dc=box(0.);trace.dt=box(1.)
    x,y,q=grid(16,64);w=box(q/q.sum())/3.
    den=3.*w.total()
    a,b,c=box(0.),box(0.),box(0.)
    for angle in (0.,1.5,3.):
        r=trace.trace(x,y,angle,0.,True)
        for z,v in zip(r[:2],r[2:]):
            z=z-(z*w).total()/den
            v=v-(v*w).total()/den
            if store is not None:store.append((z,v))
            a+=(z.square()*w).total();b+=(z*v*w).total();c+=(v.square()*w).total()
    return a,b,c


def refine(i,delta,comp):
    base=reference(i,comp)
    sensor=THICK[3]-float(content(base[1])/content(base[2]))
    dual=[];a0,b0,c0=reference(i,comp,sensor,dual)
    n,m=map(box,G[i])
    c,t=mechanical(n[1],m[1],delta,comp)
    unit=np.eye(7)[:,:,None,None]
    # c=1/R so dc/dR = -c^2. Thickness changes by one per millimeter.
    cur=[D(z,-z.square()*unit[j]) for j,z in enumerate(c)]
    th=[D(z,unit[j+4])for j,z in enumerate(t)]+[D(sensor)]
    indices=[box(1.),n[:,None],box(1.),m[:,None],box(1.)]
    x,y,q=grid(16,64);weight=box(q/q.sum())/3.
    mass=3.*weight.total()
    A,B,C=D(0.),D(0.),D(0.)
    P,Dq=D(0.),D(0.)
    p0,h0,norm=box(0.),box(0.),box(0.)
    samples=iter(dual)
    for angle in (0.,1.5,3.):
        X,Y=D(box(x)*6.25),D(box(y)*6.25)
        l=D(0.);v,w=map(D,sine_cosine(angle))
        for j in range(4):
            k=cur[j];eta=indices[j]/indices[j+1]
            rho=X.sq()+Y.sq()
            H=w-k*(X*l+Y*v)
            assert np.min(H.x.l)>0.
            inc=(H.sq()-k.sq()*rho).root()
            length=k*rho/(H+inc)
            xx=X+length*l;yy=Y+length*v;h=length*w
            cosr=(1.-(1.-inc.sq())*eta.square()).root()
            fac=cosr-inc*eta
            normal=1.-k*h
            assert np.min(normal.x.l)>0.
            l=l*eta-fac*k*xx;v=v*eta-fac*k*yy;w=w*eta+fac*normal
            assert np.min(w.x.l)>0.
            step=(th[j]-h)/w
            X=xx+l*step;Y=yy+v*step
        for z,u in ((X,l/w),(Y,v/w)):
            z=z-(z*weight).total()/mass
            u=u-(u*weight).total()/mass
            A+=(z.sq()*weight).total();B+=(z*u*weight).total();C+=(u.sq()*weight).total()
            zz,uu=next(samples)
            q=box(content(zz))
            P+=(z*q*weight).total();Dq+=(u*q*weight).total()
            p0+=(zz*q*weight).total();h0+=(uu*q*weight).total();norm+=(q.square()*weight).total()
    coeff=[]
    for value,bound in zip((a0,b0,c0,p0,h0),(A,B,C,P,Dq)):
        mag=np.maximum(abs(bound.h.l),abs(bound.h.h))
        dd=(box(mag).total()*delta).h
        v=value+I(-dd,dd)
        lo=max(v.l,bound.x.l);hi=min(v.h,bound.x.h)
        assert lo<=hi
        coeff.append(I(lo,hi))
    a,b,c,p,h=coeff
    assert c.l>0.
    result=(a-b.square()/c)*2500./3.
    support=(p-h*b/c).square()/norm*2500./3.
    assert result.h>=support.l
    return dict(sensor_origin_mm=sensor,at_center=((a0-b0.square()/c0)*2500./3.).pair(),
            coefficients=[v.pair()for v in coeff],normal_lower=float(result.l),support_lower=float(support.l),certified=[float(max(result.l,support.l)),float(result.h)])


def run(comp_str,mode='full',width='0.00001'):
    comp=bool(int(comp_str));t=time.monotonic()
    if mode=='test':
        for label in ('CDGM:D-ZPK5','HOYA:FCD505'):
            j=np.array([IREF[0],names.index(label)])
            detail=refine(j,bracket(Q(width)),comp)
            print(label,detail,'seconds',time.monotonic()-t)
        return
    tag='r2_compensated'if comp else 'r2_unmoved'
    stats=json.loads(Path('runs/'+tag+'.json').read_text())
    delta=bracket(Q(stats['delta_mm']))
    with np.load('models/'+tag+'.npz')as data:
        scores=data['bounds'];i=data['i'];valid=data['valid']
    assert valid.all()
    idx=np.flatnonzero(scores[:,0]<=REF['score'])
    print('requires refinements',len(idx))
    checks=[]
    for n,k in enumerate(idx):
        detail=refine(i[k],delta,comp)
        detail.update(row=int(k),first=names[i[k,0]],second=names[i[k,1]],raw=scores[k].tolist())
        scores[k,0]=max(scores[k,0],detail['certified'][0])
        checks.append(detail)
        print(n,'lower',scores[k,0],detail['first'],detail['second'],'seconds',round(time.monotonic()-t,2))
    order=np.argsort(scores[:,0])
    doc=dict(input=tag,alternatives=len(i),delta_mm=stats['delta_mm'],power_compensation=comp,
          geometric_lower=float(scores[order[0],0]),unresolved=int((scores[:,0]<=REF['score']).sum()),
          weakest=[dict(first=names[i[k,0]],second=names[i[k,1]],lower=float(scores[k,0]))for k in order[:5]],
          mean_value_refinements=checks)
    Path('runs/'+tag+'_tight.json').write_text(json.dumps(doc,indent=2)+'\n')
    print('lower',doc['geometric_lower'],'unresolved',doc['unresolved'],'seconds',time.monotonic()-t)


if __name__=='__main__':run(*sys.argv[1:])
