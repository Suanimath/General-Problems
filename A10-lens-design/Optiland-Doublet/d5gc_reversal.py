"""A finite-order test for strict benefit of a separated thin doublet.

For the negative-front power branch at the d-line Gaussian image, a positive
gap improves the optimal contact merit iff the two materials exchange rank
between P and P*(nF-1)/(nd-1), where P=(nd-nC)/(nF-nC). The statement holds
with any strictly positive weights on F,d,C, including axial mean removal.
Inputs here are the exact binary64 catalog values, not fitted spectra.
"""
from fractions import Fraction as F
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
from r2_extended import extend
extend()
from base import unique,names,G,V,S,load
import d5gc_thin as thin

def glass(i):
    a,b,c=[F.from_float(float(x))for x in G[i]]
    assert a>b>c>1
    v=(b-1)/(a-c)
    p=(b-c)/(a-c)
    q=p*(a-1)/(b-1)
    assert q==p+p*(1-p)/v
    return v,p,q
def opt(v1,p1,q1,v2,p2,q2):
    b=v2*(p2-p1)/(p2*(1-p2))
    power=-p2*(1-p2)/(v2*(q1-q2))
    g=b/(1-power);u=1-power*g
    rear=(1-power)/u
    assert b>0 and power<0 and u>1 and g>0 and rear>0
    for s in (0,1):
        x=(s-p1)/v1;y=(s-p2)/v2
        a=1-g*power*(1+x)
        z=a-u*(power*(1+x)+a*rear*(1+y))
        l=g+u*(1-g*rear*(1+y))-1
        assert z==0 and l==-b*y
    return [power,rear,g,u,b]
def ordered():
    ids=unique
    data={int(k):glass(int(k))for k in ids}
    d0,d1,d2=[sorted(set(a[j]for a in data.values()))for j in range(3)]
    indices=[{s:k for k,s in enumerate(h)}for h in (d0,d1,d2)]
    ranks=np.zeros((len(G),3),int)
    for k,w in data.items():ranks[k]=[idx[v]for idx,v in zip(indices,w)]
    return data,ranks
def sign(P,order):
    a,b=order[P].transpose(1,0,2)
    return (a[:,1]<b[:,1])&(a[:,2]>b[:,2])
def score(P,f,idx=None):
    """Only benefit-capable pairs need quintic roots."""
    if idx is None:
        p,q=S,S+S*(1-S)/V
        a,b=P.T
        yes=(p[a]<p[b])&(q[a]>q[b])
    else:yes=sign(P,idx)
    W,H=thin.weights(f)
    x,y=thin.colors(P);X=y-x
    power=np.minimum(0.,thin.dot(X,y)/thin.dot(X,X))
    delta=X*power[:,None]-y
    metric=W*thin.dot(delta,delta)
    if np.any(yes):metric[yes]=thin.profile(P[yes],f)
    return metric
def bound(P,f,flag):
    W,H=thin.weights(f);x,y=thin.colors(P);X=y-x
    power=np.minimum(0.,thin.dot(X,y)/thin.dot(X,X))
    delta=X*power[:,None]-y
    c=W*thin.dot(delta,delta)
    m=H*(thin.dot(y,y)/3.-np.sum(y,1)**2/9.)
    v=V[P[:,0]];w=V[P[:,1]]
    s=S[P[:,1]]*(1.-S[P[:,1]])/(v*w*w)
    ratio=W*s*s/(W*s*s+m*thin.dot(X,X))
    coarse=3.*W/(3.*W+4.*H*(v-w)**2)
    assert np.all(ratio<=coarse+1.e-13)
    ratio=np.where(flag,ratio,0.)
    return c,ratio,coarse
def independent(P,idx):
    x,y=thin.colors(P);X=y-x;Y=y*(1.+x)
    yes=sign(P,idx)
    # In direct coordinates the sign of the one-sided derivative decides
    # whether the gap branch can help. Test three unrelated metric choices.
    close=[]
    for M in [np.eye(2),np.array([[2.,-1.],[-1.,2.]])/9.,np.array([[.72,-.15],[-.15,.22]])]:
        dot=lambda z,q:np.sum((z@M)*q,axis=1)
        a,b=dot(X,y),dot(Y,y)
        c,d=dot(X,X),dot(X,Y)
        assert np.all(b>0.)
        # The sign from exact catalog ordering is authoritative near zero.
        lhs=b*c-a*d
        check=(a<0.)&(lhs<0.)
        near=np.abs(lhs)<=1.e-11*(abs(b*c)+abs(a*d))
        close.append(int(sum(near)))
        assert not np.any((yes!=check)&~near)
    p,q,g,u,b=thin.close_axis(P)
    expected=(p<0.)&(q>0.)&(g>0.)&(u>1.)
    return close,int(sum(yes!=expected))
def run(tag='d5gc_reversal'):
    start=time.process_time()
    data,r=ordered();catalog=np.asarray(unique)
    I=catalog[np.argsort(r[catalog,0],kind='stable')]
    pairs=0;cnt=0;direct=0;near=np.zeros(3,int)
    top=[];exact=[]
    groups={d:dict(total=0,reversals=0,peak=0.,best=None)for d in (0,5,10,15,20,25)}
    # Draw a reproducible stratified subset for numerical cross-checks.
    rng=np.random.default_rng(753017)
    sample=[]
    for k in range(0,len(I),24):
        ii,jj=np.nonzero(r[I[k:k+24],0,None]<r[I,0][None])
        P=np.column_stack([I[ii+k],I[jj]])
        if not len(P):continue
        flag=sign(P,r)
        pairs+=len(P);cnt+=int(flag.sum())
        _,ratio,_=bound(P,99.,flag)
        for d,row in groups.items():
            mask=V[P[:,1]]-V[P[:,0]]>=d
            row['total']+=int(sum(mask))
            row['reversals']+=int(sum(mask&flag))
            k=int(np.argmax(ratio*mask))
            if ratio[k]*mask[k]>row['peak']:
                row['peak']=float(ratio[k])
                row['best']=[names[q]for q in P[k]]
        close,mismatch=independent(P,r);near+=close;direct+=mismatch
        delta=S[P[:,0]]-S[P[:,1]]
        rel=np.abs(delta/(V[P[:,0]]-V[P[:,1]]))
        for cond in (flag,~flag):
            ix=np.flatnonzero(cond)
            if not len(ix):continue
            sample.append(P[rng.choice(ix,min(len(ix),96),replace=False)])
            j=ix[np.argmin(rel[ix])]
            top.append((float(rel[j]),bool(cond is flag),tuple(int(x)for x in P[j])))
    assert pairs==len(I)*(len(I)-1)//2
    P=np.vstack(sample);yes=sign(P,r)
    t0=time.process_time()
    metric=thin.profile(P,101.)
    full=time.process_time()-t0
    t0=time.process_time();fast=score(P,101.,r)
    elapsed=time.process_time()-t0
    err=float(np.max(abs(metric-fast)))
    assert err<1.e-13
    costs=thin.profile(P,101.,True)
    contact,margin,_=bound(P,101.,yes)
    assert np.all(contact*(1.-margin)<=metric+1.e-15)
    # A uniform all-focal-length constant. Since tan t>t and pi>3.14,
    # H>(99*3.14/120)^2*5/3 over 99--101 mm.
    cmax=F(3,4)*(F(25,4)**2/6)/((99*F(314,100)/120)**2*F(5,3))
    assert cmax<F(44,100)
    for d,row in groups.items():
        row['universal']=float(cmax/(cmax+d*d))
        assert row['peak']<=row['universal']
    g_nonzero=int(sum(costs[3][~yes]>0.))
    # Exact F,C closure of representative predicted improvement pairs.
    for a,b in P[yes][:128]:
        ans=opt(*data[int(a)],*data[int(b)])
        exact.append(ans)
    rows=[]
    for label in ('r3fit90172','r3fit90103','d5_bestApex'):
        i=load(label)[1];a,b=(data[int(k)]for k in i)
        row=dict(key=label,ids=[names[k]for k in i],
                 delta_P=float(a[1]-b[1]),delta_PF=float(a[2]-b[2]),
                 beneficial=bool(sign(i[None],r)[0]))
        print(row,flush=True);rows.append(row)
    def best(z):
        m,k,idx=min(i for i in top if i[1]==z)
        return dict(contact=float(m),ids=[names[j] for j in idx])
    result=dict(script=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
       binary_catalog=hashlib.sha256(G[unique].tobytes()).hexdigest(),materials=len(I),pairs=pairs,
       beneficial=cnt,contact_optimal=pairs-cnt,independent_close_counts=near.tolist(),
       focal_range_lower_v=groups,uniform_constant=str(cmax),
       direct_floating_disagreement=direct,exact_examples_checked=len(exact),examples=rows,
       best_contact_among_reversals=best(True),best_contact_among_others=best(False),
       numerical_sample=len(P),beneficial_sample=int(sum(yes)),max_abs_score_change=err,
       nonzero_numerical_gaps_for_contact=g_nonzero,all_root_s=full,filtered_s=elapsed,
       total_cpu_s=time.process_time()-start)
    print(result,flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
