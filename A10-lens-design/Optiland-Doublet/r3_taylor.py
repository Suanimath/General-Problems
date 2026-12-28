"""Exact directional expansion of the stationary equation in the optical
glass coordinates. Every new coefficient uses one forward/reverse ray sweep
in the truncated polynomial algebra. No step size and no numerical difference.
"""
from r3_jet import *
from r2_curvature import transport


@lru_cache(None)
def module(order):
    code=('#define ORDER '+str(order)+'\n'+Path('r3_taylor.cu').read_text()+'\n'+Path('r3_jet.cu').read_text())
    return cp.RawModule(code=code,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))


class Series:
    def __init__(self,order,grid=3):
        self.order=order
        self.jet=Jet(grid)
        self.units=cp.asarray(SG)
        mod=module(order)
        self.make,self.trace,self.grad,self.solve=(mod.get_function(a) for a in
                         ('physical','tangent','gradient','correct'))
    def coeff(self,x,i,p,H,U,order,audit=False):
        assert 2<=order<=self.order
        jet=self.jet
        q=spectral(i);n0=G[i,1];B=len(p)
        D=spectral(p)-q
        f=np.float64(x[8]+100.)
        step=((D/SM)@U.T)*SG
        T=self.order+1
        init=np.zeros((B,7,T))
        init[:,:,0]=x[:7]
        init[:,:,1]=step
        z=cp.asarray(init)
        a,d=cp.asarray(q),cp.asarray(D)
        inverse=cp.asarray(-np.linalg.solve(H[:7,:7],np.eye(7))*SG[:,None])
        raw,history,y,rhs=(cp.empty(v,dtype=cp.float64)for v in
                               [(B,14,T),(B,6,T),(B,3,15,T),(B,7)])
        I=np.int32
        test=[]
        for k in range(2,order+1):
            self.make(((B+31)//32,),(32,),(z,a,d,f,I(B),raw,history))
            self.trace((B*3,),(jet.threads,),(raw,jet.p,jet.angles,I(jet.N),y))
            self.grad(((B+31)//32,),(32,),(raw,history,y,self.units,f,I(B),I(k),rhs))
            if audit and k==2:
                ck=cp.empty_like(rhs)
                for u in [0,1]:
                    self.grad(((B+31)//32,),(32,),(raw,history,y,self.units,f,I(B),I(u),ck))
                    test.append(ck.get())
            self.solve(((B*7+63)//64,),(64,),(z,rhs,inverse,I(B),I(k)))
        return z.get(),test
    def synth(self,rank,key,order=None,audit=False,count=COUNT):
        if order is None:order=self.order
        conf=self.jet.hessian(key)
        M,b,H,_,labels=conf
        z,p,state=rank.propose(key,conf,top=count)
        if state['damping']!=0.:raise ValueError('nonconvex anchor')
        x,i,s=load(key)
        U=-np.linalg.solve(H[:7,:7],H[:7,7:])
        coeff,test=self.coeff(x,i,p,H,U,order,audit)
        assert np.isfinite(coeff).all()
        z[:,:7]=coeff.sum(axis=2)
        z=transport(z,G[p,1],G[i,1])
        labels+=len(p)*9*self.jet.N*(order-1)
        state.update(labels=labels,reverse=labels,degree=order,arithmetic_order=self.order)
        if audit:
            state.update(test0=float(np.max(abs(test[0]-b[:7]))),test1=float(np.max(abs(test[1]))),
                   terms=np.max(abs(coeff),axis=1).T.tolist())
            assert state['test0']<1.e-7 and state['test1']<1.e-7
        return z,p,state


def run(order):
    s=Series(order)
    rank=Rank()
    ref=np.load('models/r3compact.npz')
    report=json.loads(Path('runs/r3compact.json').read_text())
    rows=[]
    for a,key in enumerate(KEYS):
        pace(cp)
        z,p,state=s.synth(rank,key,audit=True)
        sl=slice((a*2+1)*8,(a*2+2)*8)
        old=ref['start'][sl]
        assert np.array_equal(p,ref['i'][sl])
        _,r,v=final_check(z,p,np.full(len(p),10,dtype=np.int32))
        best=float(np.min(r[v<=0.]))if np.any(v<=0.)else None
        err=np.abs((z[:,:7]-old[:,:7])/SG)
        s0=report['rows'][2*a+1]
        diff=np.max(abs(np.array(s0['terms'])-np.array(state['terms'][2:5])),axis=1)
        print(key,'rms',best,'series vs complex',diff,'max gradient',state['test1'])
        rows.append(dict(source=key,rms=best,delta_maxima=diff.tolist(),max_norm=float(err.max()),**state))
    Path('runs/r3taylor'+str(order)+'.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':run(int(sys.argv[1]) if len(sys.argv)>1 else 4)
