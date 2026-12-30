"""Differentiable full pupil contrasts and Seidel gradients for the competition.
All estimates are made about one common detector and a common pupil.
"""
from r5_tally import Meter, cost, build, np, qc, sys, time
from q4_cpu import CPU
from pathlib import Path

def unpacked(X):
    # Complex-differentiable form of the exact paraxial normalization.
    q=np.asarray(X);dims=q.shape[:-1]
    g=qc.inverse(q[...,25:].reshape(*dims,6,3))
    c=q[...,:12]*.0065/np.repeat(g[...,1]-1,2,axis=-1)
    t=q[...,12:23].copy()
    t[...,::2]*=g[...,1]/1.65
    return g,c,t

def parax(X,efl,fno):
    # rows [scale, S2 (d), S3 (d), front power, rear power, stop
    # magnification, full A and last-surface paraxial chief height].
    g,c,t=unpacked(X)
    A,D,B,C=1.,1.,0.,0.
    for i in range(12):
        if i==5:a=A;b=B
        n=g[...,i//2,1]
        p=(n-1)*c[...,i]*(1 if i%2==0 else -1)
        C=C-A*p;D=D-B*p
        if i==5:front=-C
        if i<11:
            r=t[...,i] if i%2 else t[...,i]/n
            A=A+C*r;B=B+D*r
    scale=-efl*C
    c=c/scale[...,None];t=t*scale[...,None]
    T=np.tan(np.deg2rad(14))
    z=-(b/a)*scale*T
    h=efl/(2*fno);u=0.;v=T
    n=1.;S2=0.;S3=0.;Ar=1.;Cr=0.
    for i in range(12):
        m=g[...,i//2,1] if i%2==0 else 1.
        k=c[...,i];p=(m-n)*k
        a1=n*(h*k+u);a2=n*(z*k+v)
        emit=(n*u-p*h)/m
        v=(n*v-p*z)/m
        hdelta=h*(u/n-emit/m)
        S2=S2+a1*a2*hdelta;S3=S3+a2*a2*hdelta
        u=emit;n=m
        if i>=6:Cr=Cr-Ar*p
        if i<11:
            h=h+t[...,i]*u;z=z+t[...,i]*v
            if i>=6:Ar=Ar+Cr*t[...,i]/m
    return np.stack([scale,S2,S3,front/scale,-Cr,a,A,z],axis=-1)
def para(x,table,R):
    if R==1:return parax(x[None],*table.cfg[:2])
    hh=1.e-22
    A=np.tile(x,(R,1)).astype(complex)
    A[1:,:R-1]+=1j*hh*np.eye(R-1)
    f=parax(A,*table.cfg[:2])
    return np.concatenate([f[:1].real,f[1:].imag/hh],axis=0)
def center(Y,wt):
    z=Y.copy()
    z[...,1]-=np.sum(z[...,1]*wt,axis=-1,keepdims=True)*wt
    return z
def projection(Y,U):
    # zeroth row is value. All remaining rows are directional derivatives.
    a=np.sum(U*U[:1],axis=-2)
    b=np.sum(Y*U[:1],axis=-2)
    b[1:]+=np.sum(Y[:1]*U[1:],axis=-2)
    d=-b/a[0]
    d[1:]-=2.*a[1:]*d[:1]/a[:1]
    return d[...,0]-d[...,1]
names=('scale','S2','S3','front','rear','stop','A','chief','FC14','FC14_7','F14','C14','d14','FC7','FC12')
def feature(f,x,R=1,it=5,full=True):
    q=f(x,R,it)
    if q is None:return None
    Y,S=q
    N=f.N
    p=para(x,f,R)
    if not np.isfinite(p).all():return None
    assert abs(p[0,0]-f.S[44])<2.e-10
    if not full:return Y,S,p
    W=np.sqrt(f.nodes[:,2])
    def view(z):return center(z.reshape(R,5,6*N+1)[...,:6*N].reshape(R,5,3,N,2),W)
    V=view(Y)
    U=np.empty_like(V)
    U[0]=center(f.slopes()*W[:,None]/np.sqrt(15),W)
    if R>1:
        Y=Y.copy();S=S.copy()
        u=x.copy();u[24]+=1.
        q=f(u,R,it)
        if q is None:return None
        a=(view(q[0])-V)/(p[0,0]*50.)
        if np.max(abs(a[0]-U[0]))>1e-8:return None
        U[1:]=a[1:]-U[:1]*(p[1:,0]/p[0,0])[:,None,None,None,None]
    d=projection(V,U)
    fc=d[...,0]-d[...,2]
    chi=(np.tan(np.deg2rad(14))/np.tan(np.deg2rad(7)))**2
    feat=np.column_stack([p,fc[:,-1],fc[:,-1]-chi*fc[:,1],d[:,-1,0],d[:,-1,2],d[:,-1,1],fc[:,1],fc[:,3]])
    assert feat.shape==(R,len(names))
    return Y,S,feat
def test():
    build();doc=[]
    rng=np.random.default_rng(22)
    for key,k in [('f4n5',5),('f4n5',7),('f4n5',14),('f4c',7),('f4gAlt',13)]:
        x,i,c=qc.baseline(key);a=Meter(c,k);before=cost(True);z=CPU(c,k)
        R,S=z(x,44,6)
        M,V=a(x,44,6);counts=cost()
        err=[np.max(abs(M-R)),np.max(abs(V-S))]
        assert max(err)<1e-6 and counts['bundle_launches']==a.N*15 and counts['aperture_launches']==12
        assert counts['unresolved_aim']==0 and counts['adjoint_calls']==30*a.N+12
        Y,s,g=feature(a,x,44,6)
        assert np.isfinite(g).all()
        r=feature(a,x,1,6)[2]
        assert np.max(abs(g[0]-r[0]))<1e-10
        h=rng.normal(size=(12,43));h[:,[0,23]]=0.
        h/=np.linalg.norm(h,axis=1)[:,None]
        def diff(step):
            def val(q):return feature(a,np.ascontiguousarray(q),1,6)[2][0]
            return np.array([(val(x+step*v)-val(x-step*v))/(2*step)for v in h])
        obs=(4*diff(1e-5)-diff(2e-5))/3
        pred=h@g[1:]
        rel=np.max(abs(pred-obs),axis=0)/np.maximum(np.max(abs(pred),axis=0),1.e-9)
        print(key,k,'abi',err,'feature_fd',rel.max(),'FC',g[0,8:],flush=True)
        assert rel.max()<2.e-4
        if k==14 and key=='f4n5':
            expected=np.array([-.00005061385018139547,.0002761465965029578,7.201732728989587,4.43395134195,-2.767781387])
            assert np.max(abs(g[0,[1,2,8,10,11]]-expected))<2.e-6
        doc.append(dict(key=key,grid=k,ulp_abs=err,meter=counts,signals=dict(zip(names,g[0])),rel=dict(zip(names,rel))))
    qc.save('runs/r5_signalTest.json',doc)
if __name__=='__main__':test()
