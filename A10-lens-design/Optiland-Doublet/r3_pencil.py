"""Pathwise ray matrices and a telescoping exact Lagrange identity.

Plane front stop only. I/O in millimetres and transverse optical momentum.
Every refraction and drift uses the actual intersection and inclination.
Reference coefficients are paraxial d-line data; they are never used for
the physical ray coordinates or for changing the lens.
"""
from r3_stationary import report
from r2_path import grid
from pathlib import Path
import numpy as np,json
PARTS=['face1','glass1','face2','air','face3','glass2','face4','to_focus','detector']


def data(key):
    d=report(key)
    s=d['prescription']['surfaces']
    assert len(s)==5 and d['prescription']['stop_surface']==0 and s[0]['radius_mm'] is None
    c=np.array([1./v['radius_mm']for v in s[1:]])
    t=np.array([v['thickness_after_mm']for v in s[1:]])
    g=np.array([v['refractive_indices_FdC']for v in d['geometry']['elements']])
    return c,t,g


def para(c,t,g):
    n=np.array([1.,g[0,1],1.,g[1,1],1.])
    a,v=[1.],[0.]
    for j in range(4):
        v.append(v[-1]-a[-1]*(n[j+1]-n[j])*c[j])
        a.append(a[-1]+t[j]*v[-1]/n[j+1])
    f=-1./v[-1]
    d=t.copy()
    d[3]=f*a[3]
    return n,np.array(a),np.array(v),f,d


def trace(c,t,g,rings=16,angles=(0.,1.5,3.),aperture=6.25):
    nd,a,v,f,d=para(c,t,g)
    px,py,w=grid(rings,rings*4)
    s=np.deg2rad(angles)
    pupil=aperture*np.stack((px,py),axis=-1)[None,None,:,:]
    incident=np.stack((np.zeros_like(s),np.sin(s)),axis=-1)[:,None,None,:]
    def dot(x,y):return np.sum(x*y,axis=-1,keepdims=True)
    air=np.ones((1,1,1,1))
    n=(air,g[0][None,:,None,None],air,g[1][None,:,None,None],air)
    x=pupil.copy();p=incident.copy()
    A,B,C,D=1.,0.,0.,1.
    components=[];faces=[];min_disc=1.
    for j in range(4):
        cz=np.sqrt(n[j]**2-dot(p,p))
        q=cz-c[j]*dot(p,x)
        rad=q*q-c[j]**2*n[j]**2*dot(x,x)
        assert np.min(rad)>0 and np.min(q)>0
        gamma=np.sqrt(rad)
        step=c[j]*dot(x,x)/(q+gamma)
        y=x+p*step
        height=cz*step
        normal=np.sqrt(n[j+1]**2-n[j]**2+rad)
        min_disc=min(min_disc,float(np.min(rad)),float(np.min(normal**2)))
        power=c[j]*(normal-gamma)
        pd=c[j]*(nd[j+1]-nd[j])
        factor=(n[j+1]+n[j])/(normal+gamma)
        assert np.min(factor)>1.-1.e-12
        A,B=A+step*C,B+step*D
        C,D=C-power*A,D-power*B
        pp=p-power*y
        wout=np.sqrt(n[j+1]**2-dot(pp,pp))
        uin=p/cz;u=pp/wout
        # Compare exact and Gaussian transfer through: vertex -> hit point
        # -> refracted line -> next vertex.
        bend=-f*a[j]*(power-pd)*y
        sag=-f*height*(v[j]*uin-v[j+1]*u)
        drift=-f*v[j+1]*d[j]*(1./wout-1./nd[j+1])*pp
        components.extend([bend+sag,drift])
        faces.append(dict(x=y,h=height,pin=p,pout=pp,cz=cz,wout=wout,power=power,
                         excess=factor-1.,normal=normal,gamma=gamma))
        post=(t[j]-height)/wout
        x=y+post*pp;p=pp
        A,B=A+post*C,B+post*D
    components.append((t[3]-d[3])*u)
    V=np.stack(components,axis=0)
    predicted=f*incident+np.sum(V,axis=0)
    assert np.min(abs(C))>.0001
    right=-1./C
    z=-A*wout/C
    axes=right*incident
    errors=dict(det=float(np.max(abs(A*D-B*C-1.))),
                matrix_height=float(np.max(abs(A*pupil+B*incident-x))),
                matrix_momentum=float(np.max(abs(C*pupil+D*incident-p))),
                intersection=float(np.max(abs(axes-z*u-x))),
                lagrange_mm=float(np.max(abs(x-predicted))))
    assert max(errors.values())<1.e-9
    return dict(X=x,P=p,U=u,R=right,Z=z,V=V,pupil=pupil,incident=incident,faces=faces,
                weights=w/w.sum(),errors=errors,mindisc=min_disc,a=a,v=v,d=d,f=f)


def centered(V,w):
    return V-(V*(w/3.)[None,:,None]).sum(axis=(-3,-2),keepdims=True)


def analyze(k,rings=16):
    c,t,g=data(k)
    u=trace(c,t,g,rings)
    X,R,U,Z,w=[u[x] for x in ('X','R','U','Z','weights')]
    weights=w[None,None,:,None]/9.
    V=centered(u['V'],w)*1000.
    E=centered(X,w)*1000.
    def sq(E):return float(np.sum(E*E*weights))
    M=sq(E)
    assert abs(M/400.-report(k)['score'])<1.e-10
    G=(V*weights).reshape(len(V),-1)@V.reshape(len(V),-1).T
    assert abs(G.sum()-M)<1.e-6
    gain=np.sqrt(np.diag(G))
    angle=G/(gain[:,None]*gain)
    # An exact separation into a sine-law and an intercept error. These
    # terms are correlated, so the cross term must also be retained.
    Y=centered(u['incident']*R,w)*1000.
    L=centered(-U*Z,w)*1000.
    assert sq(E-Y-L)<1.e-14
    # A lower bound based on x alone, independent of image height/centroid.
    d=U[:,:,:,0]**2*weights[:,:,:,0]
    bestZ=np.sum(d*Z[...,0])/np.sum(d)
    sagittal=np.sum(d*(Z[...,0]-bestZ)**2)*1.e6
    axis=[]
    for j in range(3):
        V0=w[None,:]*U[j,:,:,0]**2
        m=(V0*Z[j,...,0]).sum()/V0.sum()
        var=(V0*(Z[j,...,0]-m)**2).sum()/V0.sum()
        axis.append(dict(weighted_sagittal_intercept_um=m*1.e3,
              sd_sagittal_um=np.sqrt(var)*1.e3,minmax_z_um=[Z[j].min()*1000.,Z[j].max()*1000.],
              minmax_sine_scale_mm=[float(R[j].min()),float(R[j].max())]))
    doc=dict(key=k,rings=rings,crosschecks=u['errors'],terms=PARTS,energies_um2=M,
            telescope_rms_um=gain.tolist(),signed_projection=(G.sum(axis=1)/M).tolist(),
            gram_um2=G.tolist(),cosine=angle.tolist(),face_power_increase_max=[
                float(np.max(face['excess']))for face in u['faces']],
            sine_um2=sq(Y),intercept_um2=sq(L),cross_um2=2.*float(np.sum(Y*L*weights)),
            sagittal_ideal_z_um=bestZ*1.e3,x_only_minimum_um2=sagittal,x_only_fraction=sagittal/M,
            axes=axis)
    print(k,'sum',np.sqrt(M),'terms',np.round(gain,3))
    print('cos S2 S3',angle[2,4],'sine/intercept/cross',np.round([sq(Y),sq(L),doc['cross_um2']],6),'x floor',sagittal/M)
    return doc


def run():
    d=[analyze(k)for k in ['r3focus','r2edge','r3split0','r3split1','r2pair01','r2fit180','r2finite']]
    Path('runs/r3pencil.json').write_text(json.dumps(d,indent=2)+'\n')


if __name__=='__main__':run()

