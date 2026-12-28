"""How far is the closest real glass pair from a virtual pupil translation?

Eliminate all shape, then even allow unconstrained focal motion. The legal
response of the unchanged glasses is piecewise linear after clipping the
focal velocity to the feasible tangent cone. A lower bound for *all other
pairs in the linearized model* follows by relaxing their focal bound.
"""
from d4_opt import *
from scipy.optimize import nnls
def radius(src='d4project',dst='d4Distance'):
    p=dict(np.load(P/(src+'.npz')))
    J=p['J'];R=p['R'];L=p['L'];z=p['z'];ids=p['ids']
    assert abs(z[6]-1.)<1.e-10
    H=G[unique]@C.T;V0=L@C.T
    T=np.linalg.qr(J[:,:14],mode='r')
    t=T[6:,6:]
    v=t[:,-1];f=t[:,0]
    s=min(0.,float(f@v/(f@f)))
    best=v-s*f
    cp=best@best
    # With f tangent bound removed from all alternative glasses:
    # ||a-d u||^2 - d^2 ||b||^2 = c - 2 q d - h d^2 <= 0.
    U=np.linalg.qr(f[:,None],mode='complete')[0][:,1:].T
    u=U@v;h=max(0.,cp-u@u)
    y=U@t[:,1:7]
    a=(H-V0[0])@y[:,:3].T
    b=(H-V0[1])@y[:,3:].T
    k0=tuple(int(np.argmin(np.linalg.norm(H-L[k]@C.T,axis=1)))for k in range(2))
    c=2.*a@b.T+np.sum(a*a,-1)[:,None]+np.sum(b*b,-1)[None,:]
    q=(a@u)[:,None]+(b@u)[None,:]
    valid=V[unique][:,None]!=V[unique][None,:]
    valid[k0]=False
    # Verify the smallest distance and the first crossing via explicit QR,
    # avoiding a cancellation between nearly opposite material responses.
    assert c[valid].min()>0.
    root=np.full_like(c,np.inf)
    D=np.sqrt(np.maximum(q*q+c*h,0.))
    if h>1.e-21:
        mask=valid&(q>=0.)
        root[mask]=c[mask]/(q[mask]+D[mask])
        mask=valid&(q<0.)
        root[mask]=(D[mask]-q[mask])/h
    else:
        mask=valid&(q>0.)
        root[mask]=.5*c[mask]/q[mask]


    first=np.unravel_index(root.argmin(),root.shape)
    low=float(root[first]);alt=unique[list(first)]
    entries=[]
    for label,mat in [('closest',np.where(valid,c,np.inf)),('angle',root)]:
        i,j=np.unravel_index(mat.argmin(),c.shape)
        v0=np.r_[H[i]-V0[0],H[j]-V0[1]]
        diff=J[:,7:13]@v0
        d=0. if label=='closest' else low
        x=np.linalg.lstsq(J[:,:7],d*J[:,13]-diff,rcond=None)[0]
        y=J[:,:7]@x+diff-d*J[:,13]
        print(label,d,y@y,cp*d*d,'replay',x,[names[unique[k]]for k in (i,j)],flush=True)
        assert abs(y@y-(c[i,j]-2.*q[i,j]*d+d*d*(u@u)))<1.e-10
        if d>0.:assert abs(y@y-cp*d*d)<1.e-10
        entries.append(dict(label=label,pair=[names[unique[k]]for k in (i,j)],radius=d,distance=np.linalg.norm(y),step=x.tolist()))
    facts=dict(src=src,count=int(valid.sum()),unrestricted_f=float(v@f/(f@f)),clipped_f=s,
               same_error=cp,relaxation_gap=h,radius=low,diagnostic=entries,trials=[])
    # Exact crossing in the *linear response model*, now with the entire
    # focal interval. Minimize a convex quadratic divided by a positive
    # affine function. Because f.v>0, pairs with v.a<=0 cannot win.
    F=f@f;mix=f@v
    assert mix>0. and s==0.
    a=(H-V0[0])@t[:,1:4].T
    b=(H-V0[1])@t[:,4:7].T
    alpha=(a@f)[:,None]+(b@f)[None,:]
    beta=(a@v)[:,None]+(b@v)[None,:]
    mask=valid&(beta>0.)
    x=(-beta+np.sqrt((beta-mix*alpha/F)**2+mix*mix*c/F))/mix
    dx=np.clip(x,-2.,0.)
    per=np.full_like(c,np.inf)
    per[mask]=(c+F*(dx+alpha/F)**2)[mask]/(2.*(beta+mix*dx)[mask])
    i,j=np.unravel_index(per.argmin(),per.shape)
    hit=float(per[i,j]);delta=float(dx[i,j])
    den=J[:,7:13]@np.r_[H[i]-V0[0],H[j]-V0[1]]+J[:,6]*delta
    move=np.linalg.lstsq(J[:,:6],hit*J[:,13]-den,rcond=None)[0]
    v0=den+J[:,:6]@move-hit*J[:,13]
    assert abs(v0@v0-cp*hit*hit)<1.e-9
    facts['bounded']=dict(radius=hit,df=delta,move=move.tolist(),distance=float(np.linalg.norm(v0)),
        pair=[names[unique[k]]for k in (i,j)],positive_denominator=int(mask.sum()))
    print('bounded',facts['bounded'])
    for d in (.001,.1,1.,3.,10.,.99*low):
        margin=float((c-2.*q*d-h*d*d)[valid].min())
        facts['trials'].append(dict(virtual=d,gap=margin,closer=int(((c-2*q*d-h*d*d<0.)&valid).sum())))
    print('radius',low,'f',s,'gap',h,'valid',valid.sum())
    P.joinpath(dst+'_bound.json').write_text(json.dumps(facts,indent=1)+'\n')
if __name__=='__main__':radius(*sys.argv[1:])

