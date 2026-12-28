"""Two directional samples per order. A dual number gives both value
and slope on each side of the current material, with no trial endpoint.
"""
from r3_jet import *
from r2_curvature import transport


def continuation(jet,rank,key,degree=4,h=.1):
    conf=jet.hessian(key)
    M,b,H,_,labels=conf
    z,p,state=rank.propose(key,conf)
    if state['damping']!=0.:raise ValueError('nonconvex anchor')
    x,i,s=load(key)
    q=spectral(i);n0=G[i,1]
    D=spectral(p)-q
    f=x[8]+100.
    T=-np.linalg.solve(H[:7,:7],H[:7,7:])
    V=[np.tile(x[:7],(len(p),1)),((D/SM)@T.T)*SG]
    tau=np.array([-h,h])+1j*EPS
    u=(q+D[:,None,:]*tau[None,:,None]).reshape(-1,6)
    for k in range(2,degree+1):
        w=sum(v[:,None,:]*tau[None,:,None]**j for j,v in enumerate(V))
        _,g=reduced(jet,w.reshape(-1,7),u,n0,f)
        labels+=2*len(p)*9*jet.N
        g=.5*g[:,:7].reshape(len(p),2,7)*SG
        neg,pos=(g.real-b[:7]).transpose(1,0,2)
        nd,pd=(g.imag/EPS).transpose(1,0,2)
        # Let R(t) be the gradient minus its value at zero, R'(0)=0.
        # Even part E=(R(h)+R(-h))/(2h^2) and its slope companion.
        even=(pos+neg)/2./h**2
        even2=(pd-nd)/4./h
        odd=(pos-neg)/2./h**3
        odd2=(pd+nd)/2./h**2
        if k==2:rhs=2.*even-even2
        elif k==3:rhs=.5*(5.*odd-odd2)
        elif k==4:rhs=(even2-even)/h**2
        elif k==5:rhs=(odd2-3.*odd)*.5/h**2
        else:raise ValueError(k)
        V.append(-np.linalg.solve(H[:7,:7],rhs.T).T*SG)
    z[:,:7]=sum(V)
    z=transport(z,G[p,1],n0)
    state.update(labels=labels,reverse=labels,h=h,degree=degree)
    return z,p,state


def run(keys):
    jet=Jet(3)
    rank=Rank()
    ref=np.load('models/r3compact.npz')
    records=[]
    for a,key in enumerate(keys):
        assert KEYS[a]==key
        sl=slice((a*2+1)*8,(a*2+2)*8)
        old=ref['start'][sl]
        for k in [2,3,4,5]:
            pace(cp)
            z,p,state=continuation(jet,rank,key,degree=k)
            assert np.array_equal(p,ref['i'][sl])
            _,r,v=final_check(z,p,np.full(len(p),10,dtype=np.int32))
            best=lambda r,v:float(np.min(r[v<=0.]))if np.any(v<=0.)else None
            err=(z[:,:7]-old[:,:7])/SG
            print(key,k,state['labels'],'rms',best(r,v),'norm vs degree4',np.max(abs(err)))
            records.append(dict(key=key,rms=best(r,v),residual=np.linalg.norm(err,axis=1).tolist(),**state))
    Path('runs/r3hermite.json').write_text(json.dumps(records,indent=2)+'\n')


if __name__=='__main__':run(KEYS)
