"""Meet the two exact ray congruences in the air gap.
Use a common Gaussian transfer in the d line. A front catalogue then
depends only on the first glass and gap, a rear catalogue only on the
second glass, its internal momentum, thickness and chosen image distance.
"""
from r3_glass import *
from r3_skew import step,pz,dot,scale
from r3_pencil import data,para
import math


def gap(c,t,n):
    b,h,r,D=1,0,0,1
    for a,d,i,j in zip(c[:2],t[:2],(1,n),(n,1)):
        r-=(j-i)*a*b;D-=(j-i)*a*h
        b+=r*d/j;h+=D*d/j
    return b,h,r,D


def rebuild(b,r,tau,g,v,u,n,m,F=1):
    D=(1+b*r*tau)/b
    a=b-g*r
    e=b*tau-g*D
    x=(a-1)/e
    A=b+v*u/m
    c=[-x/(n-1),(r-x)/(a*(n-1)),(r-v)/(b*(m-1)),-(v+F)/(A*(m-1))]
    return c,[e*n,g,u,A/F],(1-F*u/(m*b))/A-F*tau


def identify(c,t,n,m):
    b,h,r,D=gap(c,t,n)
    v=r-b*c[2]*(m-1)
    A=b+v*t[2]/m;F=-v-A*c[3]*(m-1)
    return b,r,h/b,t[1],v,t[2],F


def check_rat():
    cases=[];rng=np.random.default_rng(145351)
    for t in read('runs/r3lastangle.json'):
        c,d,g=data(t['key'])
        cases.append((list(map(Q,c)),list(map(Q,d)),*map(Q,g[:,1])))
    for j in range(1000):
        c=[Q(int(k),1000)for k in rng.integers(-80,80,4)]
        d=[Q(int(k),4)for k in rng.integers(0,800,4)]
        n,m=[Q(int(k),1000)for k in rng.integers(1400,2180,2)]
        if j%4==1:d[1]=Q(0)
        if j%4==2:c[0]=Q(0)
        if j%4==3:c[3]=Q(0)
        cases.append((c,d,n,m))
    ok=0
    for c,d,n,m in cases:
        try:
            b,r,tau,g,v,u,F=identify(c,d,n,m)
            x,y,s=rebuild(b,r,tau,g,v,u,n,m,F)
        except ZeroDivisionError:continue
        assert x==c and y[:3]==d[:3]
        _,h,_,D=gap(c,d,n)
        assert b*D-h*r==1
        w=D-(m-1)*h*c[2];H=h+u*w/m
        assert s==w+(m-1)*H*c[3]
        assert H+y[3]*s==1/F
        ok+=1
    return dict(trials=len(cases),regular=ok)


def propagate(x,p,c,t,n):
    for j in range(len(c)):
        y,h,p=step(x,p,n[j],n[j+1],c[j])
        x=y+scale((t[j]-h)/pz(p,n[j+1]),p)
    return x,p


def jac(f,q):
    ans=[]
    for delta in 1.j*1.e-23*np.eye(2):
        ans.append([h.imag/1.e-23 for h in f(q+delta)])
    return [np.stack(t,axis=-1)for t in zip(*ans)]


def mat(A,x):return np.sum(A*x[...,None,:],axis=-1)
def tr(A):return A.swapaxes(-2,-1)
def solve2(A,x):
    a,b=A[...,0,0],A[...,0,1];c,d=A[...,1,0],A[...,1,1]
    u,v=x[...,0],x[...,1]
    inv=1./(a*d-b*c)
    return np.stack((inv*(u*d-b*v),inv*(a*v-c*u)),axis=-1)


def shoot(f,q,aim):
    for j in range(7):
        x,p=f(q)
        err=x-aim
        if np.max(abs(err))<3.e-14:return q,p,j
        if not np.all(np.isfinite(err)):break
        A,_=jac(f,q)
        q=q-solve2(A,err)
    raise ValueError("nonregular aiming")


class Split:
    def __init__(self,c,t,g,f=None):
        self.n,self.m=g[:,1]
        if f is None:f=para(c,t,g)[3]
        self.f=f;self.c=c*f;self.d=t/f
        self.glass=g
        self.b,self.r,self.tau,_,self.v,self.u,_=identify(self.c,self.d,self.n,self.m)
        self.D=(1-self.u/(self.m*self.b))/(self.b+self.v*self.u/self.m)-self.tau
        self.E=1./self.b+self.r*self.tau
    def panels(self,nodes):
        th=np.arange(3)*math.pi/120
        s=np.stack((th*0,np.sin(th)),axis=-1)[:,None,None,:]
        self.q=(6.25/self.f)*nodes[None,None,:,:2]
        self.w=nodes[None,None,:,2]/9.
        self.s=s
        self.gauss=self.b*(self.q+self.tau*s)
        self.imag=-self.q+self.D*s
    def forward(self,q):
        return propagate(q,self.s,self.c[:2],self.d[:2],[1.,self.glass[0][None,:,None],1.])
    def actual(self,x,p):
        return propagate(x,p,self.c[2:],self.d[2:],[1.,self.glass[1][None,:,None],1.])
    def reverse(self,im):
        q=self.s-scale(self.d[3]/pz(im,1.),im)
        x,p=propagate(q,-im,-self.c[3:1:-1],[self.u,0.],[1.,self.glass[1][None,:,None],1.])
        return x,-p
    def center(self,y):
        return y-3.*np.sum(y*self.w[...,None],axis=(1,2),keepdims=True)
    def norm(self,y):
        return np.sqrt(np.sum(self.w*dot(y,y)))
    def run(self,nodes):
        self.panels(nodes)
        b,r=self.b,self.r
        x,p=self.forward(self.q)
        img,out=self.actual(x,p)
        rev,back=self.reverse(self.imag)
        A,B=jac(self.reverse,self.imag)
        # Forward sensitivity to (x,p) from the inverse symplectic matrix.
        X,Y=jac(lambda q:self.actual(q,back),rev)[0],jac(lambda q:self.actual(rev,q),back)[0]
        sym_error=max(np.max(abs(X-tr(B))),np.max(abs(Y+tr(A))))
        at,orient=self.actual(rev,back)
        rev_error=max(np.max(abs(at-self.s)),np.max(abs(orient-self.imag)))
        assert sym_error<2.e-11 and rev_error<1.e-12
        qp,p1,it1=shoot(self.forward,self.q,self.gauss)
        im2,p2,it2=shoot(self.reverse,self.imag,self.gauss)
        im3,p3,it3=shoot(self.reverse,self.imag,x)
        Aq,Bq=jac(self.reverse,im2)
        Ai,Bi=jac(self.reverse,im3)
        u0=self.center(img-self.s)
        norm=self.norm(u0)
        # Total derivative of a target ray's momentum versus gap
        # position, used to subtract the common wavefront tilt.
        diff=(x-self.gauss)
        target=np.linalg.inv(Aq)
        lin=mat(Bq@target,diff)
        fronts=jac(self.forward,qp)
        J=fronts[1]@np.linalg.inv(fronts[0])
        bend=mat(J,diff)
        estimates={
          'paraxial':b*(p-back)-r*(x-rev),
          'symplectic':mat(tr(B),x-rev)-mat(tr(A),p-back),
          'common':b*(p1-p2),
          'common_jac':-mat(tr(Aq),p1-p2),
          'common_pullback':-mat(tr(Aq),p1-p2+bend-lin),
          'target_pullback':-mat(tr(Aq),p-p2-lin),
          'actual_gap':-mat(tr(Ai),p-p3)}
        fields={}
        for key,val in estimates.items():
            w=self.center(val)
            fields[key]=dict(RMS_um=self.norm(w)*self.f*1.e3,relative_residual=self.norm(w-u0)/norm)
        return dict(rms_um=norm*self.f*1.e3,reversibility=rev_error,symplectic_error=sym_error,
             iter=[it1,it2,it3],gap_shift_mm=np.max(np.linalg.norm(diff,axis=-1))*self.f,
             chief_shift_mm=np.max(np.linalg.norm(qp-self.q,axis=-1))*self.f,
             chart=[self.b,self.r,self.tau,self.d[1],self.v,self.u,self.d[3]],estimates=fields)


def run():
    checks=check_rat()
    nodes=pupil()[0];allrows=[]
    print(checks)
    for item in read('runs/r3lastangle.json'):
        key=item['key']
        c,t,g=data(key)
        P=Split(c,t,g)
        try:
            with np.errstate(all='raise'):r=P.run(nodes)
        except (ValueError,FloatingPointError,np.linalg.LinAlgError)as e:
            print(key,'skip',e);allrows.append(dict(key=key,skip=str(e)));continue
        native=report(key)['score']
        assert abs((r['rms_um']/20.)**2-native)<3.e-11
        print(key,[round(a['relative_residual'],5)for a in r['estimates'].values()])
        allrows.append(dict(key=key,score=native,**r))
    assert allrows[0]['key']=='r3focus'and 'skip'not in allrows[0]
    Path('runs/r3junction.json').write_text(json.dumps(dict(rational=checks,samples=allrows),indent=2)+'\n')


if __name__=='__main__':run()

