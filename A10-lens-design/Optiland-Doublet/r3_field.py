"""Exact simultaneous defocus and astigmatism identity at a finite pupil.
The norm used here is transverse spot displacement in micrometres.
The Gaussian correction is an idealized orthogonal projection with all
nonlinear fields frozen. Realizability requires a separate inverse check.
"""
from r3_triplet import readopt,Path,json,solve,check,coefficients
from r3_pencil import data,trace,para
from r3_stationary import report
from audit import System,pupil
import numpy as np


def identity(D,L):
    # Leading axis fields x wavelengths, in micrometres.
    K=D[1:]-D[:1]+2.*L[1:]
    T=np.sum(K,axis=0)
    bound=(np.sum(K*K,axis=0)-T*T/7.)/5.
    align=(7./5.)*(D[0]+T/7.)**2
    remaining=5.*np.sum((L[1:]-.4*(D[:1]+K))**2,axis=0)
    assert np.max(abs(bound+align+remaining+L[0]**2-np.sum(D*D+L*L,axis=0)))<1.e-8
    return K,bound,align,remaining


def analyze(key):
    d=report(key)
    lens=System(d)
    p,w=pupil(16,64)
    x,y=p
    w=w/w.sum()
    r=np.sqrt(np.sum((x*x+y*y)*w))
    e=np.stack((x,y),axis=-1)/r
    a=np.stack((x,-y),axis=-1)/r
    proj=np.stack((e,a))
    assert np.max(abs(np.einsum('kij,mij,i->km',proj,proj,w)-np.eye(2)))<1.e-13
    angles=[0.,1.5,3.]
    rays=np.array([[lens.trace(ang,k,p)[0].T for k in range(3)]for ang in angles])
    ctr=np.einsum('jkxi,x->jki',rays,w)
    b=(rays-ctr.mean(axis=1)[:,None,None,:])*1.e3
    true=1.e3*(ctr-ctr.mean(axis=1)[:,None,:])
    D,L=np.einsum('jkxi,lxi,x->ljk',b,proj,w)
    total=np.einsum('jkxi,jkxi,x->',b,b,w)/9.
    assert abs(total/400-d['score'])<1.e-9
    K,bound,align,rest=identity(D,L)
    sl=np.sin(np.deg2rad(angles))
    lateral=np.sum(true[:,:,1]*sl[:,None],axis=0)/(sl@sl)
    freed=np.mean(D,axis=0)
    colour=float(np.mean(freed**2)+np.mean(lateral**2)*np.mean(sl**2))
    axial=float(np.mean((D-freed)**2+L*L))
    direct=b-freed[None,:,None,None]*e
    direct[:,:,:,1]-=sl[:,None,None]*lateral[None,:,None]
    residual=np.einsum('jkxi,jkxi,x->',direct,direct,w)/9.
    assert abs(residual+colour-total)<1.e-8
    out=dict(key=key,total_um2=total,projected_rms_um=np.sqrt(residual),
        K_um=K.tolist(),D_um=D.tolist(),L_um=L.tolist(),D0_opt_um=(-K.sum(axis=0)/7.).tolist(),
        fixed_K_floor_um2=float(bound.sum()/9.),defocus_coupling_um2=float(align.sum()/9.),
        astig_coupling_um2=float(rest.sum()/9.),axis_L_um2=float((L[0]@L[0])/9.),
        D_L_total_um2=float(np.mean(D*D+L*L)),after_3_defocus_DL_um2=axial,
        affine_correction_um2=colour,affine_correction_pct=colour/total*100.,
        mean_D_um=freed.tolist(),lateral_um_per_sine=lateral.tolist())
    print(key,'bound/align/astig pct',np.round(np.array([bound.sum(),align.sum(),rest.sum()])/9/total*100,4),
          'free affine',round(colour/total*100,5),'new',np.sqrt(residual))
    if not (d['prescription']['stop_surface']==0 and d['prescription']['surfaces'][0]['radius_mm'] is None
        and len(d['prescription']['surfaces'])==5):return out
    c,t,g=data(key)
    A=B=1.;V=W=0.
    # Act on the marginal ray (A,V)=(1,0) and field ray (B,W)=(0,1).
    A,B,V,W=1.,0.,0.,1.
    n=[1.,g[0],1.,g[1],1.]
    for i in range(4):
        phi=c[i]*(n[i+1]-n[i])
        V,W=V-phi*A,W-phi*B
        A,B=A+t[i]*V/n[i+1],B+t[i]*W/n[i+1]
    assert max(abs(A*W-B*V-1.))<1.e-12
    astar=A-freed*.001/(6.25*r)
    bstar=B-lateral*.001
    bstar+=(1.-astar[1]*W[1])/(-V[1])-bstar[1]
    Fs=(1.-astar*W)/bstar
    As=astar+t[-1]*Fs
    assert abs(Fs[1]+V[1])<1.e-15
    def inv(A,F):
        c,t0,gap,u=solve(list(g[0]),list(g[1]),list(A),list(F),t[2])
        return list(c)+[t0,gap,u]
    before=inv(A-t[-1]*V,-V)
    forced=inv(As,Fs)
    state=list(c)+list(t[:3])
    out.update(input_efl_mm=(-1./V).tolist(),target_efl_mm=(1./Fs).tolist(),
        input_BFL_mm=(t[-1]-A/V).tolist(),target_BFL_mm=(As/Fs).tolist(),
        actual_gaussian_detector_A=A.tolist(),target_gaussian_detector_A=astar.tolist(),
        input_geometry=state,binary64_inverse=before,binary64_forced=forced)
    return out


def run():
    keys=['r3focus','r3_collimated','r3_cubic_collimated','r2edge','r2pair01','r2fit180','r3split0','r3split1',
          'r2finite','r3exit0','r2air1','r2bond15']
    rows=[analyze(k)for k in keys]
    Path('runs/r3field.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':run()
