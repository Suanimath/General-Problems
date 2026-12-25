"""J08. Independently switchable material blocks. Spectral cubic response.
Catalog triples have the order d, F, C. q and p use the d entrance pupil."""
from relax import *
from jets import action,coeff,scaled
from itertools import product

SURFACES=([0,1],[2],[3],[4],[5],[6,7])
def triples(z):return z[19:].reshape(3,6).T
def columns(j):return np.array([19+j,25+j,31+j])
def chart_derivative(z):
    H=np.zeros((19,6))
    for j,a in enumerate(SURFACES):
        H[a,j]=-z[a]/(z[19+j]-1.)
        H[8+MEDIA[j],j]=z[8+MEDIA[j]]/z[19+j]
    return H

def physical_change(z,i,nd):
    """Differences in (100*c,thickness) for one exact block substitution."""
    t=np.zeros((19,len(nd)));s=SURFACES[i];j=8+MEDIA[i]
    g=z[19+i]
    t[s]=z[s,None]*((g-1.)/(nd-1.)-1.)
    t[j]=z[j]*(nd/g-1.)
    return t

def new_state(z,inds,clip=True):
    y=np.r_[z[:19],np.asarray(inds).T.ravel()]
    y[:19]=transport(z[:25],y[19:25],False)[:19]
    if clip:
        lo,hi=limits(np.sign(z[:8]))
        y[:19]=np.clip(y[:19],lo,hi)
    return y

class Cubic:
    def __init__(self,z,e,beta=1.):
        self.z=z
        self.e=e
        self.beta=beta
        vals=e.main[:e.nbase+e.ncolor]
        self.bun=vals
        _,self.rows=action(z[:25],e.spec,vals)
        f=-1./abcd(z[:25])[-1,1,0]
        ep=abcd(z[:25])[9,0,1]/abcd(z[:25])[9,0,0]
        q=vals[:,:2]*abs(f)/e.spec[1]/2.;q[:,1]-=vals[:,4]*ep
        p=np.column_stack((np.zeros(len(q)),vals[:,2]))
        self.modes=[]
        for a,b,phi,t,F in self.rows:
            w=p-phi*q
            self.modes.append((-b*phi*q,-a*t*w))
            q,p=q+t*w,w
        self.ng=triples(z)

    def raw(self,i,vals):
        """(d, F, C) x sampled rays x xy x number of candidates."""
        z=self.z;g=self.ng[i];gd=g[0]
        nd=vals[:,0];j=MEDIA[i]
        n=parameters(z[:25])[-1]
        out=np.zeros((3,len(self.bun),2,len(vals)),dtype=vals.dtype)
        for k in (j,j+1):
            a,b,p,t,F=self.rows[k]
            n1,n2=n[k-1] if k else 1.,n[k]
            h=coeff(a,b,p,t,n1 if k==j else nd,nd if k==j else n2)-coeff(a,b,p,t,n1,n2)
            out+=F@h.T
            P,T=self.modes[k]
            dn=vals-nd[:,None]
            if p!=0.:
                u=dn/(nd[:,None]-1.)-(g-gd)/(gd-1.)
                out+=u.T[:,None,None,:]*P[None,:,:,None]
            if k==j:
                u=dn/nd[:,None]-(g-gd)/gd
                out+=u.T[:,None,None,:]*T[None,:,:,None]
        return out

    def residual(self,i,vals):
        y=self.raw(i,vals)
        k=self.e.nbase
        main=y[0,:k]
        if self.e.full_d:
            dummy=np.zeros((*main.shape[:2],1),dtype=main.dtype)
            R=self.e.primary.residual(np.concatenate((dummy,main),axis=-1))[:,1:]
        else:R=main[:2,1]*np.sqrt(2.)
        C=self.e.color_terms(y[:,k:])
        return np.vstack([R,np.sqrt(self.beta)*C,np.zeros((10,len(vals)))])

    def derivative(self,i):
        values=self.ng[i]+1.e-24j*np.eye(3)
        return self.residual(i,values).imag/1.e-24

def switch_responses(z,choices,e,r,J,beta=1.,mode='anchored',clip=True):
    """Column i,g approximates a whole glass move before geometric recourse.
    'anchored' has the true first derivative and the exact spectral cubic.
    Order and rank claims apply to the uncorrected, unclipped cubic columns."""
    H=chart_derivative(z)
    lo,hi=limits(np.sign(z[:8]))
    B=J[:,:19]
    m=Cubic(z,e,beta) if mode in ('anchored','cubic') else None
    changes=[];jumps=[]
    for i,V in enumerate(choices):
        fixed=z[columns(i)]
        diff=(V-fixed).T
        moved=physical_change(z,i,V[:,0])
        K=J[:,columns(i)].copy()
        K[:,0]+=B@H[:,i]
        if mode=='linear':A=K@diff
        elif mode=='ambient':A=J[:,columns(i)]@diff+B@moved
        elif mode=='cubic':A=m.residual(i,V)
        elif mode=='anchored':
            A=m.residual(i,V)+(K-m.derivative(i))@diff
        else:raise ValueError(mode)
        if clip:
            d=np.clip(z[:19,None]+moved,lo[:,None],hi[:,None])-z[:19,None]
            A+=B@(d-moved)
            moved=d
        changes.append(A);jumps.append(moved)
    return changes,jumps

def spectral_scale(z,p,eps,spec=BASE_SPEC):
    n=triples(z)
    return np.array([trace(z[:25],scaled(p,eps),spec[1],False,n[:,0]+eps**2*(n[:,k]-n[:,0]))[0][:,:,0] for k in range(3)])
def check(z,e):
    m=Cubic(z,e)
    names=['N-BK7','S-LAH55VS','S-NPH3','S-TIM6','P-SF67','LAH59']
    N=model().index[model().id(names)]
    target=new_state(z,N,False)
    U=sum(m.raw(i,v[None,:])[...,0] for i,v in enumerate(N))
    ep=[]
    for j in range(8):
        v=triples(z).copy()
        for i in range(3):
            if j&(1<<i):v[i]=N[i]
        ep.append(new_state(z,v,False))
    samples=[]
    for eps in [.50,.37,.27,.2,.14,.1]:
        vals=[spectral_scale(x,m.bun,eps) for x in ep]
        diff=spectral_scale(target,m.bun,eps)-vals[0]
        def mixed(k):return np.linalg.norm(sum((-1)**(k-j.bit_count())*vals[j] for j in range(2**k)))
        samples.append([eps,np.linalg.norm(diff),np.linalg.norm(diff-eps**3*U),mixed(2),mixed(3)])
    samples=np.array(samples)
    orders=np.polyfit(np.log(samples[:4,0]),np.log(samples[:4,2:]),1)[0]
    S=np.column_stack([m.residual(i,model().index[::19]) for i in range(6)])
    sig=np.linalg.svd(S,compute_uv=False)
    r,J,meta=e.evaluate(z,True)
    checks=[]
    for size in [1.e-2,3.e-3,1.e-3,3.e-4,1.e-4]:
        values=triples(z)+size*(N-triples(z))
        real=e.evaluate(new_state(z,values,False),False)[0]-r
        A,h=switch_responses(z,[v[None,:] for v in values],e,r,J,mode='anchored',clip=False)
        checks.append([size,np.linalg.norm(real),np.linalg.norm(real-sum(a[:,0] for a in A))])
    checks=np.array(checks)
    slope=np.polyfit(np.log(checks[-3:,0]),np.log(checks[-3:,2]),1)[0]
    return dict(z=z,glasses=names,samples=samples,orders=orders,singular=sig[:14],correction=checks,slope=slope)
def run():
    root=DATA/'J08';guard=Guard(root)
    data=[]
    for i,j in enumerate((0,2,3)):
        z=np.array(read(DATA/f'J07/trial_{j}.json')['rounded']['z'])
        t=check(z,color_rule())
        print(j,t['orders'],t['slope'],t['singular'][[0,8,9]],flush=True)
        data.append(t);save(root/'checks.json',data)
        guard.tick(i+1,4)
    for v in data:
        require(max(abs(v['orders']-[5.,5.,7.]))<.45,'order')
        require(v['singular'][9]<1.e-8,'rank')
        require(abs(v['slope']-2.)<.05,'local derivative')
    guard.tick(4,4,True)
if __name__=='__main__':run()

