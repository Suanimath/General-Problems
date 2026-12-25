"""J04. Additive cubic position defects at fixed paraxial surface transfers."""
from local import *
from itertools import combinations
from math import comb

def action(x,spec=BASE_SPEC,p=None):
    """Five vector columns per surface. Depend on the common paraxial path only."""
    rule=Rule(spec)
    p=rule.bundle if p is None else p
    mats=abcd(x)
    f=-1./mats[-1,1,0]
    ep=mats[9,0,1]/mats[9,0,0]
    c,d,n=parameters(x)
    vs=np.r_[1.,n[:-1]]
    power=(n-vs)*c
    tau=d/n
    q=p[:,:2]*abs(f)/spec[1]/2.
    q[:,1]-=p[:,4]*ep
    v=np.column_stack((np.zeros(len(p)),p[:,2]))
    rows=[]
    # Future height is a*q_post + b*p_post immediately after a surface, before its translation.
    for j in range(11):
        after=mats[-1]@np.linalg.inv(mats[2*j+1])
        a=after[0,0];b=after[0,1]+a*tau[j]
        w=v-power[j]*q
        dot=lambda x,y:np.sum(x*y,axis=1)[:,None]
        basis=np.stack((dot(q,q)*v,dot(q,q)*q,dot(v,v)*q,dot(q,v)*q,dot(w,w)*w),axis=-1)
        rows.append((a,b,power[j],tau[j],basis))
        q,v=q+tau[j]*w,w
    return rule,rows

def coeff(a,b,p,t,n,m):
    """Rows are catalog candidates, columns the five local vector monomials."""
    n,m=np.broadcast_arrays(np.atleast_1d(n),np.atleast_1d(m))
    c=p/(m-n) if p!=0. else np.zeros_like(m)
    D=a*p/(2*n*m)
    E=-b*p/(2*n*m)
    return np.column_stack((D-b*p*c/(2*n),D*n*c+E*(n*c)**2,E,2*E*n*c,a*t/(2*m*m)))

def contribution(x,values,spec=BASE_SPEC,raw=False):
    """Changes in image position, or the fixed-weight linear residual vector.
    The array in slot i is for changing only material i to each value supplied."""
    rule,rows=action(x,spec)
    c,d,n=parameters(x)
    out=[]
    for i,j in enumerate(MEDIA):
        z=np.asarray(values[i],float)
        delta=np.zeros((rule.trace_size,2,len(z)))
        for k in (j,j+1):
            a,b,p,t,A=rows[k]
            l,r=(n[k-1] if k else 1.),n[k]
            E=coeff(a,b,p,t,l if k==j else z,z if k==j else r)-coeff(a,b,p,t,l,r)
            delta+=A@E.T
        if raw:out.append(delta)
        else:
            padded=np.concatenate((np.zeros_like(delta[:,:,:1]),delta),axis=2)
            out.append(rule.residual(padded)[:,1:])
    return out

def scaled(p,e):
    u=p.copy()
    u[:,:3]*=e
    u[:,3]=np.sqrt(1-u[:,2]**2)
    u[:,4]=p[:,4]*e  # scale the entrance-plane coordinate, independently of the direction sine
    return u
def direct(x,p,e):
    y,info=trace(x,scaled(p,e),5.,False)
    return y[:,:,0]
def verify(x):
    # Use finite (not differential) material jumps. Exact transfer, not constrained clipping.
    n=x[19:]
    target=np.array([1.7,1.612,1.53,1.59,1.84,1.67])
    states=[transport(x,target)]
    delta=contribution(x,[[v] for v in target],raw=True)
    approx=sum(d[:,:,0] for d in delta)
    e=Rule()
    heights=[]
    for b in range(8):
        y=n.copy()
        for i in range(3):
            if b&(1<<i):y[i]=target[i]
        heights.append(transport(x,y))
    errors=[];pairs=[];triples=[]
    for a in (.55,.4,.28,.2,.14,.1):
        paths=[direct(y,e.bundle,a) for y in heights]
        def defect(k):
            z=sum(((-1)**(k-i.bit_count()))*paths[i] for i in range(2**k))
            return np.linalg.norm(z)
        actual=direct(states[0],e.bundle,a)-paths[0]
        errors.append([a,np.linalg.norm(actual),np.linalg.norm(actual-approx*a**3)])
        pairs.append(defect(2));triples.append(defect(3))
    # Rank after selection on a much wider, formal material interval.
    table=contribution(x,[np.linspace(1.45,2.02,17)]*6)
    sig=np.linalg.svd(np.column_stack(table),compute_uv=False)
    singular=[np.linalg.svd(v,compute_uv=False)[:6] for v in table]
    A=abcd(x)
    err=max(np.max(abs(abcd(z)-A)) for z in states+heights)
    h=np.log(np.array(errors)[:4,0])
    orders=[np.polyfit(h,np.log(np.array(v)[:4]),1)[0] for v in (np.array(errors)[:,2],pairs,triples)]
    return dict(x=x,target=target,transfer=err,errors=errors,pairs=pairs,triples=triples,orders=orders,
                svd=sig[:10],per_glass=singular)
def main():
    root=DATA/'J04';guard=Guard(root)
    cases=read(DATA/'J03/seeds.json')
    vals=[]
    for j,x in enumerate([pack(PAPER,indices(PAPER_G)[1]),np.array(cases[3]['x']),np.array(cases[5]['x'])]):
        a=verify(x);vals.append(a)
        print(j,a['orders'],a['transfer'],a['svd'][:7],flush=True)
        guard.tick(j+1,4)
    save(root/'jet.json',vals)
    for a in vals:
        require(a['transfer']<5.e-11 and a['svd'][5]<1.e-8,'matrix or rank')
        require(max(abs(np.array(a['orders'])-[5,5,7]))<.5,'order')
    guard.tick(4,4,True)
if __name__=='__main__':main()
