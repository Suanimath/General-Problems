"""Profile the exact residual curvature to second order, including ray nonlinearity.

The material transport fixes paraxial d-line power of each interface and
reduced length of each glass interval. The predictor never replaces scoring.
"""
from base import N,V,S,names,G,load,measure,evalcpu,NC
from project import allpairs
import numpy as np
from pathlib import Path
import json
import time
import sys

SG=np.array([.04,.4,.4,1.,.02,.4,.25])
SM=np.array([.07,.17,.006,.07,.17,.006])


def spectral(i):
    return np.stack((N[i],np.log(V[i]),S[i]),axis=-1).reshape((*i.shape[:-1],6))


def actual(h):
    n,v,s=h.reshape(2,3).T
    d=(n-1.)/np.exp(v)
    return np.column_stack([n+d*(1.-s),n,n-d*s])


def transport(z,n,N0):
    z=z.copy()
    z[...,0:2]*=((N0[0]-1.)/(n[...,0]-1.))[...,None]
    z[...,2]*=(N0[1]-1.)/(n[...,1]-1.)
    z[...,3]*=n[...,0]/N0[0]
    z[...,5]*=n[...,1]/N0[1]
    return z


def hessian(src,step=.001,k=3):
    z,i,s=load(src)
    assert s in (0,1,2,3,10,11)
    g0=spectral(i)
    def trace(x):
        g=g0+SM*x[7:]
        w=z.copy();w[:7]+=SG*x[:7]
        w=transport(w,g[::3],N[i])
        y=evalcpu(w,actual(g),s,k,0.)[0]
        assert np.max(abs(y[:-NC]))<.01
        return y[:-NC]*1.e3
    r=trace(np.zeros(13))
    D=np.eye(13)*step
    p=np.array([trace(u) for u in D]);m=np.array([trace(-u) for u in D])
    J=(p-m)/(2.*step)
    R=np.diag((p+m-2.*r)@r/step**2)
    for a in range(len(D)):
        for b in range(a):
            h,l=D[a],D[b]
            J2=(trace(h+l)+trace(-h-l)-trace(h-l)-trace(l-h))*.25/step**2
            R[b,a]=R[a,b]=r@J2
    H=J@J.T
    return z,i,s,g0,float(r@r),J@r,H,R


def schur(H,g):
    A=H[:7,:7];B=H[:7,7:]
    spectrum=np.linalg.eigvalsh(A)
    # If the starting geometry is not interior, regularize as a ranking model.
    damping=max(0.,1.e-6-spectrum[0])
    U=-np.linalg.solve(A+damping*np.eye(7),B)
    K=H[7:,7:]+B.T@U
    linear=g[7:]+U.T@g[:7]
    return K,linear,U,damping


def forecast(src,P,top=4096):
    z,i,s,h,C,g,H,R=hessian(src)
    reverse=V[i[0]]>V[i[1]]
    if reverse:P=P[:,::-1]
    K,a,U,d=schur(H+R,g)
    B,b,T,_=schur(H,g)
    # Relative change on each spectral coordinate. Use a fourth-power cost
    # to keep material predictions local far from a supporting design.
    scores=[]
    for start in range(0,len(P),32768):
        q=P[start:start+32768]
        y=(spectral(q)-h)/SM
        t=np.sum((y*np.array([.56,.7,.32,.56,.7,.32]))**2,axis=1)
        q2=C+2*(y@a)+np.sum((y@K)*y,axis=1)
        q1=C+2*(y@b)+np.sum((y@B)*y,axis=1)
        drift=np.sum((y@U.T)**2,axis=1)
        predicted=q2+.003*t**2+1.e-4*drift**2
        scores.append(np.column_stack((predicted,q2,q1,t,drift)))
    score=np.concatenate(scores)
    order=np.argpartition(score[:,0],top)[:top]
    order=order[np.argsort(score[order,0])]
    pairs=P[order].copy()
    x=np.tile(z,(len(order),1))
    y=(spectral(pairs)-h)/SM
    x[:,:7]+=(y@U.T)*SG
    x=transport(x,N[pairs],N[i])
    ref=q2=None
    m=score[order]
    tag=np.array([src]*top)
    record=dict(anchor=src,base_rms2_um=C,slot=int(s),stabilizer=float(d),
        gradient=a.tolist(),reduced_H=K.tolist(),reduced_GN=B.tolist(),
        response=U.tolist(),pairs_scored=len(score),
        preferred=[dict(names=[names[t]for t in q],quadratic=float(r[1]),gn=float(r[2]),
                        regularized=float(r[0]))for q,r in zip(pairs[:4],m[:4])],
        predicted_lower=int(np.sum(score[:,0]<C-1.e-10)))
    print(src,'rms',np.sqrt(C),'low',record['predicted_lower'],'best',record['preferred'][0])
    return (x,pairs,np.full(top,s),m[:,0],m,tag),record


def test():
    a=hessian('plane',.001,3)
    b=hessian('plane',.0005,3)
    c=hessian('plane',.0005,4)
    summary=[]
    for z,i,s,h,C,g,H,R in [a,b,c]:
        K,v,U,d=schur(H+R,g)
        assert d==0.
        summary.append(dict(geometry_eigenvalues=np.linalg.eigvalsh((H+R)[:7,:7]).tolist(),
                        reduced_eigenvalues=np.linalg.eigvalsh(K).tolist(),
                        K=K.tolist(),v=v.tolist()))
    err=max(np.max(abs(np.array(a['K'])-np.array(summary[-1]['K'])))for a in summary[:-1])
    print("curvature convergence",err)
    Path('runs/r2_schur_test.json').write_text(json.dumps(summary,indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='test':
        test()
    else:
        tag,n=sys.argv[1:3]
        start=time.monotonic()
        pairs=allpairs();reports=[];data=[]
        for src in sys.argv[3:]:
            row,report=forecast(src,pairs,int(n))
            data.append(row);reports.append(report)
            print('seconds',round(time.monotonic()-start,2))
        z,i,s,c,h,sources=map(np.concatenate,zip(*data))
        np.savez('models/'+tag+'.npz',z=z,i=i,s=s,c=c,h=h,source=sources)
        Path('runs/'+tag+'.json').write_text(json.dumps(reports,indent=2)+'\n')
