"""Contrast of three-line coordinates, thin glass tests and a thick extension.

All coefficients here use exactly the contest's F, d, C indices. The
quadratic Buchdahl representation alone is invertible, not extra evidence.
Retaining translated lens thicknesses introduces extra physical terms.
"""
from pathlib import Path
import json, sys
import numpy as np
from r2_extended import extend
extend()
from base import G, V, S, names, unique, load
from d5gc_chart import key_data, frame, focus
WAVE=np.array([.4861327,.5875618,.6562725])
def omega(wave=WAVE,ref=WAVE[1]):
    x=wave-ref
    return x/(1.+2.5*x)
def coefficients(table=G):
    om=omega()[[0,2]]
    M=np.column_stack([om,om*om])
    # eta=(n-n_d)/(n_d-1), normalized by refracting power.
    return ((table[:,[0,2]]-table[:,1,None])/(table[:,1,None]-1.))@np.linalg.inv(M.T)
def reconstruct(eta,nd):
    om=omega()
    return nd[:,None]+(nd-1.)[:,None]*(eta@np.array([om,om*om]))
def reference574(table=G):
    # Interpolate all three values at the historical base wavelength.
    # This supplies no measured spectrum beyond the three contest lines.
    w=omega(ref=.574)
    H=np.column_stack([np.ones(3),w,w*w])
    a=table@np.linalg.inv(H.T)
    return a[:,1:]/(a[:,0,None]-1.)
def scalar_modes(P,mode,eta=None):
    i,j=P.T
    if mode=='trad':
        # Contact achromat, normalized secondary spectrum.
        return np.abs((S[i]-S[j])/(V[i]-V[j]))
    if eta is None:eta=coefficients()
    angle=np.arctan2(eta[:,1],-eta[:,0])
    if mode in ('angle','angle574'):return np.abs(angle[i]-angle[j])
    if mode=='delta':return -np.abs(eta[i,0]-eta[j,0])
    raise KeyError(mode)
def add_product(base,x,q,y1,y2):
    # base_i + x*(1+y1*w+y2*w²)*q, truncated through order 2.
    a0,a1,a2=base;b0,b1,b2=q
    return a0+x*b0, a1+x*(b1+y1*b0), a2+x*(b2+y1*b1+y2*b0)
def setup(t):
    z=t['x'];f=t['f']
    n,m=t['L'][:,1]
    d=10*z[3:6]/f
    c=z[:3]*f*.01
    r=[(n-1)*c[0],(1.-n)*c[1],(m-1)*c[2]]
    tau=[d[0]/n,d[1],d[2]/m]
    A,C=1.,0.
    for power,tau_j in zip(r,tau):
        C-=power*A;A+=tau_j*C
    # C - p4*A = -1 exactly in these normalized coordinates.
    r.append((C+1.)/A)
    return r,tau
def entries(t,P,eta=None):
    """Second-order normalized sensor row of two air-spaced thick elements.

    Match every d-line refraction and reduced translation. The same glass
    multiplies both of its refracting powers by 1+u while the reduced
    thickness is multiplied by 1/(1+h*u), h=(nd-1)/nd.
    """
    if eta is None:eta=coefficients()
    r,tau=setup(t)
    zero=(0.,0.,0.);one=(1.,0.,0.)
    a,b,c,d=one,zero,zero,one
    for j in range(4):
        I=P[:,j//2]
        v,w=eta[I].T
        c=add_product(c,-r[j],a,v,w)
        d=add_product(d,-r[j],b,v,w)
        if j in (0,2):
            h=1.-1./G[I,1]
            u=-h*v;z=u*u-h*w
            dist=tau[j]
        else:
            u=z=0.
            dist=tau[1]if j==1 else t['Z']
        a=add_product(a,dist,c,u,z)
        b=add_product(b,dist,d,u,z)
    return a,b
def evaluate(row,om):
    return row[0]+np.asarray(row[1])[...,None]*om+np.asarray(row[2])[...,None]*om**2
def contrast(t,P,eta=None):
    om=omega()
    rows=entries(t,P,eta)
    ax,lf=[evaluate(r,om)for r in rows]
    # Independent of the arbitrary reference plane offset for a common centroid.
    # Field and pupil weights come from the competition itself.
    ra=6.25**2/2;rb=t['f']**2*np.mean(np.tan(np.deg2rad([0.,1.5,3.]))**2)
    return ra*np.var(ax,axis=1)+rb*np.var(lf,axis=1)
def delta_row(t,P,eta=None):
    om=omega()[[0,2]]
    rows=entries(t,P,eta)
    # Subtract the same approximation at the anchor, preserving its zero.
    a0=entries(t,t['i'][None],eta)
    return np.column_stack([evaluate(r,om)-evaluate(b,om)for r,b in zip(rows,a0)])
def gc_prediction(t,P,eta=None):
    D=delta_row(t,P,eta)
    K=t['G']+t['C']
    J=K[:5,:5]-np.outer(K[:5,5],K[5,:5])/K[5,5]
    X=np.column_stack([np.ones(len(D)),D])
    return np.einsum('ni,ij,nj->n',X,J,X)
def exact(t,P,om,eta):
    n,m=G[P,1].T
    h=eta[P,0]*om+eta[P,1]*om**2
    colors=G[P,1]+(G[P,1]-1)*h
    return np.column_stack(focus(frame(t['frame'],t['X'],t['Y'],n,m,*colors.T),t['Z']))
def test(tag='d5gc_buch'):
    eta=coefficients();alt=reference574()
    ng=reconstruct(eta[unique],G[unique,1])
    diff=np.max(abs(G[unique]-ng))
    assert diff<1.e-15
    rng=np.random.default_rng(82918)
    P=rng.choice(unique,(4096,2));P=P[V[P[:,0]]<V[P[:,1]]]
    out=dict(max_index_error=diff,catalog=len(unique),pairs=len(P),seeds=[])
    for key in ('r3fit90172','r3fit90103','d5_bestApex'):
        t=key_data(key)
        rows=entries(t,P,eta)
        errors=[]
        for om in (.1,.05,.025,.0125):
            YY=np.column_stack([evaluate(r,np.array([om]))[:,0]for r in rows])
            error=float(np.max(np.abs(YY-exact(t,P,om,eta))))
            errors.append(error)
        ratio=np.array(errors[:-1])/errors[1:]
        assert np.all((ratio>7.)&(ratio<9.)),(key,ratio)
        i,j=t['i']
        dx=delta_row(t,t['i'][None],eta)[0]
        assert np.max(abs(dx))<1.e-14
        rec=dict(key=key,ids=[names[i],names[j]],eta=eta[[i,j]].tolist(),
            angle_deg=float(np.degrees(scalar_modes(np.array([[i,j]]),'angle',eta))[0]),
            angle_574_deg=float(np.degrees(scalar_modes(np.array([[i,j]]),'angle574',alt))[0]),
            delta_eta1=float(abs(eta[i,0]-eta[j,0])),
            thin_secondary=float(scalar_modes(np.array([[i,j]]),'trad')[0]),
            max_unscaled_errors=errors,error_ratio=ratio.tolist())
        out['seeds'].append(rec)
        print(key,rec['angle_deg'],rec['delta_eta1'],rec['thin_secondary'],ratio)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':test(*sys.argv[1:])
