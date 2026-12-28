"""Re-evaluate the previous Schur selector on the new computer, in FP64.
Original step, physical scales, regularization and quartic surcharge are
from r2_curvature.py. The order of reductions can vary across devices.
"""
from r2_extended import extend
extend()
from r2_curvature import SG,SM,spectral,schur,transport,hessian,actual
from base import G,load,grid,V,N,NC,names
from project import allpairs
from pathlib import Path
import numpy as np,sys,json,time


def build(key,k=3,step=.001):
    from gpu import cp,source
    from duty import pace
    x,i,s=load(key);assert s==10
    q=spectral(i)
    delta=np.eye(13)*step
    pairs=np.array([(j,l)for j in range(13)for l in range(j)],int)
    v,w=delta[pairs[:,0]],delta[pairs[:,1]]
    # Preserve the original binary64 perturbation table, including the precise
    # division by exp(log(V)) and the operation order from r2_curvature.
    points=np.vstack((np.zeros(13),delta,-delta,v+w,-v-w,v-w,-v+w))
    h=q+points[:,7:]*SM
    g=cp.asarray(np.array([actual(s)for s in h]))
    z=np.tile(x,(len(g),1));z[:,:7]+=points[:,:7]*SG
    z=cp.asarray(transport(z,h[:,::3],N[i]))
    run=cp.RawModule(code=source,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true')).get_function('evaluate')
    pace(cp)
    nodes,it=grid(k);size=len(nodes)
    Y=cp.empty((len(z),18*size+NC))
    run(((len(z)+63)//64,),(64,),(z,g,cp.full(len(z),10,dtype=cp.int32),cp.asarray(nodes),
                np.int32(len(z)),np.int32(size),np.int32(it),np.int32(1),Y,np.float64(0.),np.int32(9)))
    Y=1000.*Y[:,:-NC]
    r=Y[0];p=Y[1:14];m=Y[14:27]
    J=(p-m)/(2.*step)
    A=cp.diag((p+m-2.*r)@r/step**2)
    y=Y[27:].reshape(4,len(pairs),-1)
    T=(y[0]+y[1]-y[2]-y[3])*.25/step**2@r
    a,b=map(cp.asarray,pairs.T);A[a,b]=T;A[b,a]=T
    assert float(abs(Y).max())<10.
    return np.array([float(r@r)]),(J@r).get(),(J@J.T).get(),A.get(),len(Y)*9*len(grid(k)[0])


def propose(key,top=8192,alternative=None):
    from gpu import cp
    from duty import pace
    start=time.monotonic()
    x,i,s=load(key)
    if alternative is None:M,g,H,R,labels=build(key)
    else:M,g,H,R,labels=alternative
    K,v,U,d=schur(H+R,g)
    A,B=[cp.asarray(u) for u in (K,U)]
    q=spectral(i)
    P=allpairs()
    if V[i[0]]>V[i[1]]:P=P[:,::-1]
    P=P.astype(np.int32,order='C')
    pool=cp.asarray(np.column_stack((N,np.log(V),(N-G[:,2])/(G[:,0]-G[:,2]))))
    raw=[]
    for j in range(0,len(P),65536):
        pace(cp)
        y=(pool[cp.asarray(P[j:j+65536])].reshape(-1,6)-cp.asarray(q))/cp.asarray(SM)
        t=cp.sum((y*cp.asarray([.56,.7,.32,.56,.7,.32]))**2,axis=1)
        val=M[0]+2.*(y@cp.asarray(v))+cp.sum((y@A)*y,axis=1)
        drift=cp.sum((y@B.T)**2,axis=1)
        raw.append((val+.003*t**2+1.e-4*drift**2).get())
    scores=np.concatenate(raw)
    assert np.isfinite(scores).all()
    order=np.argsort(scores,kind='stable')
    pp=P[order[:top]]
    z=np.tile(x,(top,1))
    z[:,:7]+=(((spectral(pp)-q)/SM)@U.T)*SG
    z=transport(z,N[pp],N[i])
    # Set the comparison focal length before real re-ranking.
    z[:,8]=.999997
    return z,pp,order,dict(key=key,labels=labels,seconds=time.monotonic()-start,
        K=K.tolist(),gradient=v.tolist(),response=U.tolist(),damping=d,origin=M[0])


def verify():
    for key in ['r2flint00','r3split1']:
        _,i,_,_,cost,grad,H,R=hessian(key)
        out=np.load('runs/'+key+'_schur.npz')
        g=out['g'];Hp=out['H'];Rp=out['R']
        def relative(x,y):return np.linalg.norm(x-y)/np.linalg.norm(x)
        print(key,relative(grad,g),relative(H,Hp),relative(R,Rp))
        assert abs(cost-out['M'][0])<1.e-8
        assert max(relative(grad,g),relative(H,Hp),relative(R,Rp))<1.e-6
        k,l,u,_=schur(H+R,grad);a,b,c,_=schur(Hp+Rp,g)
        print('sensitivity schur',relative(k,a),relative(l,b),relative(u,c))
        assert max(relative(k,a),relative(l,b),relative(u,c))<1.e-4


if __name__=='__main__':
    if 'gpu' in sys.argv:
        for key in ('r2flint00','r3split1'):
            M,g,H,R,labels=build(key)
            print(key,M,labels)
            np.savez_compressed('runs/'+key+'_schur.npz',M=M,g=g,H=H,R=R)
    else:verify()
