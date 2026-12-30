"""Locate a fold of the finite-aperture six-moment map. This is not
necessarily a caustic of the physical bundle. Use real full detector residuals.
"""
from d5_curves import *
import d4_projection as pr
from scipy.optimize import root

@lru_cache(None)
def angular(n,m):
    # Same weights and x/y parity as d5_modes. Angle starts at +x here.
    q,w=pr.grid(n,m)
    x,y=(q/6.25)[0,0].T
    w=np.sqrt(w)[None,None,:]/.06
    r=x*x+y*y
    ang=np.sin(np.deg2rad(np.array([0.,1.5,3.])))[:,None,None]
    a=np.array([1.,0.,-1.])[None,:,None]
    c=np.ones((3,3,len(x)))
    def vec(x,y):return np.stack((x*c*w,y*c*w),-1).ravel()
    B=np.stack([vec(-x*a/2,-y*a/2),vec(.5*x*(r-2/3),.5*y*(r-2/3)),
            vec(0.,-ang*a/2),vec(x*y*ang,.5*(x*x+3*y*y-1)*ang),
            vec(x*(ang**2-np.mean(ang**2)),y*(ang**2-np.mean(ang**2))),
            vec(-x*.5*ang**2,y*.5*ang**2)])
    O=B/np.linalg.norm(B,axis=1)[:,None]
    assert np.max(abs(O@O.T-np.eye(6)))<1.e-11
    return O

class Lens:
    def __init__(self,key,n,m):
        l,i,s=load(key)
        assert s in (10,0)
        self.i=i;self.s=int(s);self.l=l
        self.n=n;self.m=m
        self.H=angular(n,m);self.calls=0
        self.f=100+l[-1];self.L=G[i]
        self.anchor=point(l,i)
        self.reference=self.val(self.anchor)
        self.r0=self.H@self.reference
        self.lam0=norm(self.r0)
        self.Q=row_space(self.r0)
        self.e=self.r0/self.lam0
    def to_native(self,u):
        p,y,z,b,c,d=u
        n,m=self.L[:,1];a=1+p*np.exp(b);B=a+y*np.sinh(c)/25.
        return np.r_[-p/(n-1)*100/self.f,(y-p)/((n-1)*a)*100/self.f,(y-z)/((m-1)*B)*100/self.f,
               np.exp(b)*n*self.f*.1,np.sinh(c)*self.f*.004,np.exp(d)*m*self.f*.1,0.,.5,self.l[-1]]
    def val(self,u):
        l=self.to_native(u)
        z=np.r_[l[:6],l[8],np.zeros(7),float(self.s==0)]
        self.calls+=1
        return pr.residual(z,self.L,self.n,self.m)
    def jac(self,u):
        return np.column_stack([self.val(u+1.e-20j*b).imag*1.e20 for b in np.eye(6)])
    def constraint(self,u):
        return self.Q@(self.H@self.val(u))
    def moment(self,u):
        return self.e@(self.H@self.val(u))
    def phi(self,u):
        a=self.H@self.jac(u)
        v=np.linalg.svd(self.Q@a,full_matrices=True)[2][-1]
        if v@self.direction<0:v*=-1.
        return np.r_[self.constraint(u),self.e@a@v*.1]
    def find_fold(self,b,h):
        self.direction=h
        sol=root(self.phi,b,options={'xtol':2.e-10,'eps':3.e-13})
        assert norm(self.phi(sol.x))<1.e-9,(sol.message,self.phi(sol.x))
        return sol.x
    def target(self,u,t):
        y=root(lambda x:self.H@self.val(x)-self.r0*t,u,jac=lambda x:self.H@self.jac(x),options={'xtol':1.e-10})
        assert norm(self.H@self.val(y.x)-self.r0*t)<1.e-9
        return y.x
    def at(self,u):
        x=self.to_native(u)
        v=self.val(u)
        J=self.jac(u);B=self.H@J
        A=self.Q@B
        t=np.linalg.svd(A)[2][-1]
        if t@self.direction<0:t=-t
        h=2.e-5
        c=self.H@((self.jac(u+h*t)-self.jac(u-h*t))@t)/(2*h)
        du=np.linalg.solve(np.vstack((A,t)),np.r_[-self.Q@c,0.])
        d2=self.e@(c+B@du)
        e=self.H@v
        nr,g,inf=trace(x,self.i,self.s,16,64,full=True)
        x[6]=10*inf[21]
        rec=eval_one(x,self.i,self.s,32,64,True)
        return dict(unit=u.tolist(),z=x.tolist(),cost=float(v@v),dominant=float(e@e),
            secondary=float(v@v-e@e),ratio=float(self.e@e/self.lam0),sigma=np.linalg.svd(B,compute_uv=False).tolist(),
            restricted_sigma=np.linalg.svd(A,compute_uv=False).tolist(),equality_error=norm(self.constraint(u)),
            free_slope=float(self.e@B@t),free_curvature=float(d2),full_slope=float(2*v@(J@t)),
            tangent=t.tolist(),score16=float(nr@nr),slack16=float(min(g)),check32=rec)
def run(tag='d5_caustic',key='d4plane10',src='d5_fold'):
    t0=time.monotonic()
    arc=np.load('runs/'+src+'.npz')['arr_1']
    x,i,s=load(key)
    u=point(arc[4,8:17],i);a=point(arc[6,8:17],i);dir=a-u
    report=[]
    for n,m in [(6,16),(10,32),(16,64)]:
        f=Lens(key,n,m)
        u=f.find_fold(u,dir)
        fo=f.at(u);ref=f.at(f.anchor)
        a=f.target(a,1.)
        companion=f.at(a)
        assert norm(a-f.anchor)>.1 and fo['free_curvature']>0.
        delta=.995
        left=f.at(f.target(f.anchor,delta))
        right=f.at(f.target(a,delta))
        row=dict(grid=[n,m],key=key,reference=ref,fold=fo,same_six=companion,near=left,far=right,calls=f.calls,wall=time.monotonic()-t0)
        print('grid',n,'fold ratio',fo['ratio'],'sigma',fo['sigma'][-1],fo['restricted_sigma'][-1],'D2',fo['free_curvature'],'slope',fo['full_slope'],
            'traces',f.calls,'t',round(row['wall'],2),flush=True)
        for k in ('reference','fold','same_six','near','far'):
            a0=row[k]
            print(k,np.round([a0['cost'],a0['dominant'],a0['secondary'],a0['score16'],a0['slack16']],10),flush=True)
        report.append(row)
        Path('runs/'+tag+'.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
