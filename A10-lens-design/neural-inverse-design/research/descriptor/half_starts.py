"""Construct two halves without importing a reference lens.
One part of the pool inherits LDG material tuples. The rest uses only the
released catalogue and first-order optics. No completed run's geometry.
"""
from search_cost import *
import half_map as hm
from catalog_search import unique,TRANSFORM
from scipy.stats import qmc

def ranked(first):
    return sorted(first['first'],key=lambda a:(a['after']['F'],a['index']))

def draw_ids(samples,first,fixed=False):
    """Complete 6-tuples, side recombination or broad contrasts. The last
    class prefers high index and weak dispersion in the positive components.
    No glass numbers, and no fitted geometries, are stored in the rule.
    """
    U=np.asarray(samples)
    bank=np.array([v['after']['ids']for v in ranked(first)])
    complete=bank[(len(bank)*U[:,1]**1.7).astype(int)].copy()
    if fixed:return complete,np.zeros(len(U),int)
    mode=(U[:,0]*4.).astype(int)
    pair=mode==1
    alt=bank[(len(bank)*U[:,2]**1.7).astype(int)]
    complete[pair,3:]=alt[pair,3:]
    use=unique()
    nd,nc,nf=catalog()[0][use].T
    abbe=(nd-1.)/(nf-nc)
    def centered(x):return (x-x.mean())/x.std()
    def order(x):return use[np.argsort(-x,kind='stable')]
    p=order(centered(nd)+.82*centered(abbe))
    m=order(-.32*centered(nd)-centered(abbe))
    for j in range(6):
        ids=p if j in (0,1,4,5) else m
        # Still keep the entire support. Power bias determines rank only.
        pick=(len(ids)*U[:,j+1]**np.where(mode==3,3.,1.3)).astype(int)
        complete[mode>=2,j]=ids[pick[mode>=2]]
    return complete,mode

def petzval(h):
    one=np.ones_like(h[...,:1])
    inv=np.concatenate([one,1./h[...,9:10],one,1./h[...,10:12],one],axis=-1)
    return -.01*np.sum(np.diff(inv,axis=-1)*h[...,:5],axis=-1)

def aberrations(a,b,sensor,f=CODE_F):
    # Same reference entrance plane for all three indices.
    front=hm.product(hm.translation(FIXED[0]),hm.matrix(a))
    pupil=front[...,1]/front[...,0]
    color=[]
    for k in range(3):
        q=hm.para(a,b,k)
        A=q[...,0]+sensor*q[...,2]
        B=q[...,1]+sensor*q[...,3]
        axial=A*(EPD/2.)
        lateral=(B-pupil*A-f)*np.tan(np.deg2rad(FOV))
        color.append(np.stack([axial,lateral],axis=-1))
    loss=np.stack(color,axis=-2)
    sag=.5*(petzval(a)+petzval(b))*(f*np.tan(np.deg2rad(FOV)))**2
    return loss,sag*(.5*EPD/f)

def shape_group(x,g):
    sign=np.where(x[:,2]<.5,1.,-1.)
    c3=sign*(.1+np.abs(2.*x[:,2]-1.)*2.5)
    v=np.column_stack([-.65+2.25*x[:,0],1.05+2.95*x[:,1],c3,
                        4.+10.*x[:,3],3.5+13.5*x[:,4],1.65+6.8*x[:,5]])
    n=hm.catalog_planes(g)
    # End faces cannot change B. Place a provisional small air gap here.
    mock=np.column_stack([np.zeros(len(v)),v[:,:3],np.zeros(len(v)),v[:,3],
                          .4+5.6*x[:,6]**2,v[:,4:],n])
    return v,n,hm.matrix(mock)[:,1]

def generate(first,exponent=14,fixed=False,stream=0):
    """Solve B and beta simultaneously using two proposed intra-group gaps."""
    seed=int(np.random.SeedSequence([first['seed'],73,stream]).generate_state(1)[0])
    x=qmc.Sobol(23,scramble=True,seed=seed).random_base2(exponent)
    g,kind=draw_ids(x[:,:7],first,fixed)
    a0,n0,b0=shape_group(x[:,7:14],g[:,:3])
    # Some back halves mirror the inner shape, some are independent.
    y=np.where((x[:,22]<.42)[:,None],x[:,7:14],x[:,14:21])
    a1,n1,b1=shape_group(y,g[:,5:2:-1])
    a=.50+.40*x[:,21]
    B=np.maximum(b0,b1)
    q=FIXED.sum()/(4.*a)
    beta=(a*CODE_F-q-B)/(a*CODE_F+q)
    target=hm.symmetric(a,beta)
    left=hm.factor(target,a0,n0,False)
    right=hm.factor(target,a1,n1,False)
    ok=hm.allowed(left)&hm.allowed(right,True)&(beta>.055)&(beta<.92)
    ok&=(np.max(abs(left[:,:5]),axis=1)<5.8)&(np.max(abs(right[:,:5]),axis=1)<5.8)
    ids=np.flatnonzero(ok)
    z=hm.join(left[ids],right[ids],beta[ids]*CODE_F)
    color,pet=aberrations(left[ids],right[ids],z[:,18])
    return z,g[ids],color,pet,kind[ids],ids

def diversity_key(z):
    n=z[19:].reshape(3,6).T@TRANSFORM.T
    # A small weight on material offsets prevents identical shapes winning every slot.
    return np.r_[z[:10],z[10:18]/7.,z[18]/20.,.15*n.ravel()]

def spaced(entries,retain,radius,quota=None):
    """Lower merit is better. Exclusion preserves diversity, with deterministic
    fallback when the requested number of separated candidates is unavailable."""
    rows=sorted(entries,key=lambda r:r['value'])
    if len(rows)<=retain:return rows
    T=np.stack([diversity_key(x['z'])for x in rows])
    active=np.ones(len(rows),bool);sel=[];counts=Counter()
    for level in (radius,radius*.45,0.):
        for k,v in enumerate(rows):
            if not active[k]:continue
            group=v.get('source','')
            if level and quota is not None and counts[group]>=quota:continue
            if level and sel and np.min(np.sum((T[sel]-T[k])**2,axis=1))<level*level:continue
            sel.append(k);active[k]=False;counts[group]+=1
            if len(sel)==retain:return [rows[i]for i in sel]
    return [rows[i]for i in sel]

def evaluated(packet,z,indices,size=256):
    """Preserve scalar task order and exceptions for a packet-capable GPU."""
    if not hasattr(packet,'work_many'):
        for i in indices:
            try:r,h,_,_=packet.work(z[i])
            except ArithmeticError:continue
            yield i,r,h
        return
    for i in range(0,len(indices),size):
        ix=indices[i:i+size]
        bad,y,h,_,_=packet.work_many(np.asarray(z)[ix])
        for j,t in enumerate(ix):
            if not bad[j]:yield t,y[j],h[j]

def bank(L,first,fixed=False,keep=36,exponent=14,take=1536,stream=0):
    M=L.meter
    M.algebra('first_order',2**exponent)
    z,g,color,pet,kind,ids=generate(first,exponent,fixed,stream)
    # Use these terms only for prescreening. New optical calls are below.
    cost=np.sum(color[:,1:,:]**2,axis=(1,2))+.3*pet**2
    order=np.argsort(cost,kind='stable')
    if len(z)>take:
        # Leave support for large residuals and nonlinear compensation.
        head=int(.75*take)
        order=np.r_[order[:head],order[np.linspace(head,len(z)-1,take-head,dtype=int)]]
    bundle=L.packet('4a',5,0,1.)
    groups=Counter();pool=[]
    for i,r,h in evaluated(bundle,z,order):
        v=float(r[:,0]@r[:,0]+(.065*min(0.,min(h)))**2)
        if not np.isfinite(v):continue
        src='matrix%d'%kind[i]
        groups[src]+=1
        pool.append(dict(z=z[i],ids=g[i],value=v,source=src,origin=int(ids[i]),stream=stream))
    select=spaced(pool,keep,2.35,quota=max(2,keep//2))
    info=dict(draw=2**exponent,admissible=len(z),tested=len(order),usable=len(pool),
              groups=groups,selected=len(select),stream=stream,glasses_fixed=fixed)
    return select,info

def direct(first,n=25):
    rows=[]
    for p in ranked(first)[:n]:
        try:z,g=point(p['after'])
        except ArithmeticError:continue
        rows.append(dict(z=z,ids=g,value=p['after']['F'],source='ldg',origin=p['index']))
    return rows

