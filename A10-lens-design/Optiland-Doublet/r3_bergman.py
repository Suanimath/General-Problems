"""Boundary moments of the real wavefront on output-momentum annuli.
Compare to area integration and to the prescribed uniform-stop score."""
from r3_action import *
from r3_glass import read
from numpy.polynomial.legendre import leggauss


def vec(v):return v[...,0]+1j*v[...,1]


class Map:
    def __init__(self,key,R=6.25):
        c,t,g=data(key);f=para(c,t,g)[3];self.args=(c,t,g)
        self.scale=f/R;self.R=R;self.p=inputs()[1];self.key=key
        X,P,_,S=action(c,t,g,np.zeros((1,1,1,2)),self.p)
        self.H=X;self.V=vec(P);self.S=S

    def phase(self,r,n):
        th=2.*np.pi*(np.arange(n)+.5)/n
        s=np.asarray(r).reshape((-1,1,1))
        a=s*np.stack([np.cos(th),np.sin(th)],axis=-1)
        q=self.R*a.reshape((1,1,-1,2))
        x,v,_,b=action(*self.args,q,self.p)
        z=(self.V-vec(v))*self.scale
        F=(b-self.S+dot(q,self.p)-dot(x-self.H,v))*self.scale
        return q,z,F,vec(x-self.H)

    def jac(self,q):
        cols=[]
        for i in np.eye(2):
            dv=action(*self.args,q+1.e-23j*i,self.p)[1].imag/1.e-23
            cols.append(-self.R*self.scale*dv)
        return cols[0][...,0]*cols[1][...,1]-cols[0][...,1]*cols[1][...,0]


def edge(z,F,k,scale):
    n=z.shape[-1]
    # Periodic differentiation, half-step samples, Nyquist mode omitted.
    h=np.fft.fftfreq(n)*n
    if n%2==0:h[n//2]=0.
    dz=np.fft.ifft(1j*h*np.fft.fft(z),axis=-1)
    w=z/scale
    p=w[...,None]**k
    u=(w.conj()[...,None]**(k+1))/np.where(k==-1,1,k+1)
    if -1 in k:u[...,k==-1]=np.log(abs(w)**2)[...,None]
    b=(-2j*np.pi/n)*np.einsum('...rk,...r->...k',p,F*dz)
    G=(-1j*np.pi*scale/n)*np.einsum('...rk,...rn->...kn',p*dz[...,None],u)
    return b,G


def interior(lens,lo,hi,k,scale,n,s):
    t,v=leggauss(s)
    r=(hi-lo)*.5*t+.5*(hi+lo)
    q,z,F,X=lens.phase(r,n)
    J=lens.jac(q)
    w=J*np.repeat(r*v,n)*(hi-lo)*np.pi/n
    p=(z[...,None]/scale)**k
    b=np.einsum('...rk,...r->...k',p,X*w)
    G=np.einsum('...rk,...rn->...kn',p*w[...,None],p.conj())
    v=np.sum(abs(X)**2*w,axis=-1)
    return b,G,v,J.min(-1),J.max(-1)


def variance(h,w,v):
    # h in mm relative to chief, w cell area, v projected raw energy.
    # Aggregate across all three wavelengths and cells before centering.
    area=w.sum((0,2));mean=(w*h).sum((0,2))/area
    return float(2500.*((v+w*(h-mean[None,:,None])**2).sum((0,2))/3.).mean())


def calc(lens,radii=(.5,1.),degree=3,n=32,direct=0):
    assert radii[-1]==1. and np.all(np.diff(radii)>0.)
    _,Z,L,_=lens.phase(radii,n)
    Z=Z.reshape((3,3,len(radii),n));L=L.reshape(Z.shape)
    h=[];area=[];avg=[];ener=[];other=[];src=[];test=[]
    for j,R in enumerate(radii):
        r=radii[j-1]if j else 0.
        scale=np.sqrt(r*R)if j else R
        k=np.arange(-degree if j else 0,degree+1)
        zero=np.where(k==0)[0][0]
        b,M=edge(Z[:,:,j],L[:,:,j],k,scale)
        if j:
            p,Q=edge(Z[:,:,j-1],L[:,:,j-1],k,scale);b-=p;M-=Q
        skew=np.max(abs(M-M.conj().swapaxes(-2,-1)))
        M=.5*(M+M.conj().swapaxes(-2,-1))
        assert np.min(np.linalg.eigvalsh(M))>0.
        a=M[...,zero,zero].real
        t=b[...,zero].imag/a
        projection=np.linalg.solve(M,b[...,None])[...,0]
        energy=(projection*b.conj()).sum(axis=-1).real-a*t*t
        assert np.min(energy)>-1.e-15
        h.append(t+lens.H[:,:,0,1]);area.append(a/np.pi);avg.append((R*R-r*r)/(a/np.pi));ener.append(energy/np.pi)
        if direct:
            bx,G,v,lower,upper=interior(lens,r,R,k,scale,2*n,direct)
            test.append(dict(lo=r,hi=R,skew=float(skew),moment=float(np.max(abs(b-bx))),
                 gram=float(np.max(abs(M-G))),min_J=float(lower.min()),max_J=float(upper.max()),
                 unresolved=float((v-energy-a*t*t).min())))
            other.append((v-a*t*t)/np.pi);src.append(upper)
    h,w,v,d=map(np.stack,(h,area,ener,avg))
    out=dict(rings=len(radii),degree=degree,n=n,uniform_proxy=variance(h,w*d,v*d),
             weighted_projection=variance(h,w,v),radii=list(radii))
    if direct:
        s=np.stack(src);q=np.stack(other)
        out.update(direct_nodes=direct,details=test,weighted_truth=variance(h,w,q),sampled_cap_proxy=variance(h,w/s,v/s),
                   lower_jac=min(r['min_J']for r in test))
    return out


def run(tag='r3bergman',*keys):
    if not keys:keys=[v['key']for v in read('runs/r3lastangle.json')]
    rows=[]
    for key in keys:
        t=Map(key);true=report(key)['score'];results=[]
        for nr in (1,2,4,8):
            r=np.arange(1,nr+1)/nr
            for nt,ns in ((64,10),(128,24)):
                q=calc(t,r,3,nt,ns)
                s=q['details']
                if max(v['moment']for v in s)<1.e-8 and max(v['gram']for v in s)<1.e-7:break
            assert max(v['moment']for v in s)<1.e-8 and max(v['gram']for v in s)<1.e-7
            if q['lower_jac']>0:
                assert q['weighted_projection']<=q['weighted_truth']+1.e-8
                assert min(v['unresolved']for v in s)>-1.e-11
            results.append(q)
        print(key,true,[round(q['uniform_proxy']/true,6)for q in results],results[-1]['lower_jac'])
        rows.append(dict(key=key,nominal=true,results=results))
    Path('runs/'+tag+'.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

