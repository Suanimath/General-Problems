"""Check asymptotic order of chromatic interaction compensation."""
import third_order as jet
from check_half import *

def check(key,source,entry,guard):
    x,g=point(source)
    a,b=half(x),half(x,True)
    na=.65*a[9:]+.35*np.array(entry['n1'])
    nb=.65*b[9:]+.35*np.array(entry['n2'])
    A,B=refit(a,na),refit(b,nb)
    z=join(np.array([a,a,A,A]),np.array([b,B,b,B]),x[18])
    q=family(1.)[:33,:2]
    h=np.array([0.,9.8,14.]);eps=np.array(entry['sizes'])
    results=[]
    for k in range(3):
        coeff=jet.coefficients(z,k)
        aa,bb=jet.ray_jet(z,k)
        d=np.max(abs(jet.basis(*jet.PROBES.T)@coeff.T-(aa+bb).transpose(1,2,0)))
        require(d<1.e-10,'basis')
        raw=[];mixed1=[];mixed3=[];single=[]
        def rms(r):return np.sqrt(np.mean(np.sum(r*r,axis=-1)))
        def cross(M):return (M[0]-M[1])-(M[2]-M[3])
        for u in eps:
            Y=np.array([trace(pt,family(u),k,False,EPD*u)[0][...,0]for pt in z]).reshape(4,len(h),-1,2)
            pred=jet.predict(coeff,q,h,u)
            p1=jet.predict(coeff*np.r_[1.,1.,[0.]*6],q,h,u)
            single.append(rms(Y-pred))
            def interaction(V):
                R=cross(V)
                return rms(R[:,1:]-R[:,:1])
            raw.append(interaction(Y))
            mixed1.append(interaction(Y-p1))
            mixed3.append(interaction(Y-pred))
        require(np.allclose(raw,entry['records'][k]['effects'],atol=1.e-12,rtol=1.e-10),'same perturbation')
        slopes=[np.log(np.array(y[:-1])/np.array(y[1:]))/np.log(eps[:-1]/eps[1:])
                   for y in (single,raw,mixed1,mixed3)]
        results.append(dict(line=k,raw=raw,single=single,linear=mixed1,cubic=mixed3,slopes=slopes,
                            basis_error=d,cross_coeff=cross(coeff)))
        guard.tick(0,1)
    return dict(key=key,eps=eps,records=results)
def run():
    root=DATA/'LD01e';guard=Guard(root);allrows=[]
    for j,(key,v) in enumerate(read(DATA/'DG32/subset.json').items()):
        dest=root/f'{key}.json'
        if not dest.exists():save(dest,check(key,v,read(DATA/'LD01d'/dest.name),guard))
        allrows.append(read(dest))
    for line in range(3):
        t=[x['records'][line]for x in allrows]
        m=np.median([x['slopes']for x in t],axis=0)
        print(line,m[:,-1].round(4),np.median([[x[a][0]for a in ('raw','linear','cubic')]for x in t],axis=0),
              max(max(abs(np.array(x['cross_coeff'])))for x in t),flush=True)
    guard.tick(16,16,True)
if __name__=='__main__':run()

