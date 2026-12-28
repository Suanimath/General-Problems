"""Local profile for coupled dispersive and absorptive material substitutions.
Real indices use the differential Snell map. Extinction derivatives are
centred differences on the SAME optical ray model, normalized per colour.
"""
from spectral import pack
from moments import energy
from envelope import options
from shadow import labels
from pathlib import Path
import numpy as np
import json,os,sys


def profile(key,n=6,m=7):
    data=json.loads(Path('runs/'+key+'_envelope.json').read_bytes())
    os.environ['WIDE_DISCRETE']='256'
    task,ordinary,x=pack(key)
    task.gap,task.margin,task.stop_clearance,task.dlimit,E,F=data['reserve']
    task.full_stop=data['flat_support']
    task.cap_limit=data.get('cap_limit',.995)
    assert task.slot==4 and abs(E-ordinary[-2])<1.e-8 and abs(F-ordinary[-1])<1.e-8
    energy(task,256,12,9)
    r,g,M=task.evaluate(x,n,m)
    print(key,'nominal loss',np.mean((1-M.v)**2),'slack',g.v.min(),flush=True)
    keep=np.flatnonzero(g.v<3.e-7)
    active=np.array([labels(task)[k] for k in keep])
    alpha=task.absorb.copy()
    def ev(h):
        task.absorb=alpha.copy();task.absorb[:,::2]+=h.reshape(8,3).T
        return task.evaluate(ordinary,n,m)[0].v.copy()
    assert np.max(abs(ev(np.zeros(24))-r.v))<1.e-7
    eps=2.e-5
    Jalpha=np.stack([(ev(q)-ev(-q))/(2*eps)for q in eps*np.eye(24)],axis=1)
    dx=np.random.default_rng(2299401).standard_normal(24)
    step=3.5e-6
    der=(ev(dx*step)-ev(-dx*step))/(2*step)
    err=np.linalg.norm(Jalpha@dx-der)/np.linalg.norm(der)
    print('extinction test error',err,'rank',len(active),active.tolist(),flush=True)
    assert err<.0005
    task.absorb=alpha
    A=r.j[:,:33]/np.sqrt(8.)
    B=np.column_stack([r.j[:,35:],Jalpha,r.v])/np.sqrt(8.)
    C=g.j[keep,:33];D=np.column_stack([g.j[keep,35:],np.zeros((len(keep),24)),g.v[keep]])
    size=np.linalg.norm(C,axis=1)
    C=C/size[:,None];D=D/size[:,None]
    C=np.vstack([C,np.eye(33)[np.argmax(abs(x[:16]))]])
    D=np.vstack([D,np.zeros((1,49))])
    rank=np.linalg.matrix_rank(C)
    assert rank==len(C)
    N=np.linalg.qr(C.T,'complete')[0][:,rank:]
    T0=np.linalg.lstsq(C,-D,rcond=None)[0]
    fits={}
    for i,lam in enumerate([.000035,.00016,.00062]):
        reg=lam*np.diag(np.r_[np.ones(16),np.full(16,.27),1])
        a=np.vstack((A,reg))
        b=np.vstack((B,np.zeros((33,49))))
        T=T0+N@np.linalg.lstsq(a@N,-(a@T0+b),rcond=None)[0]
        assert np.max(abs(C@T+D))<1.e-7
        Q=np.linalg.qr(np.vstack((a@T+b,np.diag([lam*.40]*24+[0.]*25))),mode='r')
        test=np.r_[np.random.default_rng(874+i).normal(size=48),1.]
        assert np.allclose(np.linalg.norm(Q@test)**2,np.linalg.norm((a@T+b)@test)**2+(.40*lam)**2*test[:24]@test[:24],rtol=1.e-11)
        fits['Q'+str(i)]=Q;fits['T'+str(i)]=T
    np.savez('models/'+key+'_absorb.npz',x=x,I=task.I,err=err,active=active,
        alpha=alpha[:,::2].T,slot=task.slot,efl=E,fno=F,n=n,m=m,**fits)


if __name__=='__main__':
    for key in sys.argv[1:]:profile(key)
