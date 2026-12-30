"""Cemented-stop covector matching, then true-chromatic paired refinement.

p_x=n(s_x+s_z dz/dx) and p_y=n(s_y+s_z dz/dy). Snell's law is exactly
p_left=p_right on the common sphere, and p_right is computed by shooting
to the desired common image. Features whiten this defect by the real rear
image Jacobian and remove only a common field centroid per RGB triplet.
"""
import numpy as np
from scipy.spatial import cKDTree
from collections import Counter
from w5rest_generator import Generator,merge,candidate_anchor,Side,spectrum,geometry
from w5rest_chart import Anchor,N,ABS,NAMES,ROOT,put
from w5rest_trace import Kernel,normalized,physical_config
from w5rest_momentum import shoot,drain,Basis
from w5rest_solver import Budget,Task,Timeout
import os,sys

def radial(ring):
    # Simpson in the area variable r^2, angular equispaced at each radius.
    w=np.r_[1./6.,np.full(ring,1./(6.*ring)),np.full(ring,4./(6.*ring))]
    assert abs(w.sum()-1.)<1.e-12
    return w
def lag_model(P,L,R,delta):
    """First edge term in 1-MTF plus phase dephasing at the sensor.
    A diagnostic. The real discrete MTF objective is used for optimization.
    """
    nr=(len(P)-1)//2
    w=radial(nr)
    weight=np.exp(-L[...,2]-R[...,2])
    energy=weight@w
    arc=np.abs(P[1:nr+1])
    W=weight[...,1:nr+1]@arc/arc.sum(0)
    width=np.stack((R[...,1+nr//2,6]-R[...,1,6],R[...,1+nr*3//4,7]-R[...,1+nr//4,7]),-1)
    if width.min()<=.01 or energy.min()<=0.:raise ArithmeticError('band')
    bands=(4.*20.*np.array([.0004861327,.0005875618,.0006562725])/np.pi)[:,None]/width
    area=bands*W/energy[...,None]
    phase=2.*np.pi*20.*delta
    zz=weight[...,None]*w[:,None]*np.exp(1j*phase)
    term=(1.-area)*zz.sum(-2)/energy[...,None]
    return np.mean((1.-abs(term.mean(-2)))**2,axis=(-1,-2))

def spectrum_features(basis,groups,back):
    # Match one or both sides using the standardized near-axis response
    # to the full matrix. Use the primary entrance radius and edge angle.
    def half(a,I,k,back):
        idx=range(6,16) if back else range(6)
        A=1.;D=1.;C=B=0.
        for i in idx:
            m=N[I[i//2],k]
            p=a[i]*(m-1.)*(1.-2*(i%2))
            C-=p*A;D-=p*B
            g=a[16+i]/(m if not i%2 else 1.)
            A+=g*C;B+=g*D
        return np.array([[A,B],[C,D]])
    a=basis.a;I=basis.I
    L=np.array([half(a,I,k,False) for k in (0,2)])
    R=np.array([half(a,I,k,True) for k in (0,2)])
    cur=np.array([[half(g.model,g.ids,k,back) for k in (0,2)]for g in groups])
    # First variations in the same sensor frame. Equal signs indicate a
    # first-order chromatic response cancellation.
    m=(-(cur-R)@L if back else R@(cur-L))
    h=np.array([a[32]/a[35],np.tan(np.deg2rad(30.))])
    return (m*np.array([1.,.24])[:,None]*h).reshape(len(groups),-1)

def phase_features(basis,groups,back):
    P=np.stack([q.residual for q in groups])
    # Remove one common chief offset per field only (same value for all
    # colours), retaining a small explicit lateral magnification penalty.
    delta=np.einsum('fwrji,bfwri->bfwrj',basis.J,P-basis.back[...,:2])
    w=radial(basis.ring)
    mu=(delta*w[:,None]).sum(-2).mean(2)
    centered=(delta-mu[:,:,None,None,:])*np.sqrt(w[:,None])
    return np.column_stack((centered.reshape(len(P),-1),.05*mu.reshape(len(P),-1)))

def match(basis,L,R,work,mode,keep=60,neighbors=3):
    if not L or not R:return []
    feature=spectrum_features if mode=='matrix' else phase_features
    X=feature(basis,L,False);Y=feature(basis,R,True)
    work.check()
    pairs=[]
    for back,(a,b) in enumerate(((X,Y),(Y,X))):
        k=min(neighbors,len(a))
        d,q=cKDTree(a).query(b,k=k,workers=1)
        i=q.ravel();j=np.repeat(np.arange(len(b)),k)
        pairs.append((d.ravel(),j,i) if back else (d.ravel(),i,j))
    ds,left,right=(np.concatenate(t) for t in zip(*pairs))
    sel=np.unique(left*len(R)+right,return_index=True)[1]
    ds,left,right=(t[sel] for t in (ds,left,right))
    work.stats['pairs_retrieved']+=len(sel)
    # Nominal alias (anchor) and duplicates do not enter the scored pool.
    valid=np.array([(L[l].sig!=() or R[r].sig!=()) and
                    (np.any(L[l].ids!=basis.I) or np.any(R[r].ids!=basis.I) or len(R[r].glue)>1)
                    for l,r in zip(left,right)])
    if not valid.any():return []
    ds,left,right=(t[valid] for t in (ds,left,right))
    ranking=ds+np.array([(L[l].violation+R[r].violation)*.35 for l,r in zip(left,right)])
    order=np.argsort(ranking)[:max(keep*6,64)]
    src=[L[l] for l in left[order]];dst=[R[r] for r in right[order]]
    if mode!='matrix':
        fronts=np.stack([q.target for q in src])
        backs=np.stack([q.target for q in dst])
        J=backs[...,10:14].reshape(backs.shape[:-1]+(2,2))
        Yhat=np.einsum('...ij,...j->...i',J,fronts[...,:2]-backs[...,:2])
        try:score=lag_model(basis.P,fronts,backs,Yhat)
        except ArithmeticError:score=np.full(len(src),.5)
        ranking[order]=score+.012*ranking[order]
        work.stats['lag_reranked']+=len(score)
    work.check()
    result=[]
    for i in order[np.argsort(ranking[order])[:keep]]:
        g=L[left[i]];h=R[right[i]]
        a,I,c=merge(g,h)
        if np.isfinite(ranking[i]):
            result.append((float(ranking[i]),a,I,c,(g.j,h.j,g.power)))
    return result

def gather(gen,mode,amount=192):
    rng=gen.rng;b=gen.b;w=gen.w
    result=[]
    for family in range(24):
        w.check()
        amp=rng.uniform(.22,1.)
        if mode in ('matrix','moment') or (family%4==0 and mode not in ('contact','shear')):
            L=[candidate_anchor(b,False)]
            R=[candidate_anchor(b,True)]
            for j in (1,2):
                L.extend(gen.batch(j,amount//2,amp=amp))
            for j in (4,5,6,7):
                R.extend(gen.batch(j,amount//4,amp=amp))
            if mode=='union':
                R.extend(gen.batch(5,amount,glue=True,amp=1.))
        elif mode=='contact':
            L=[candidate_anchor(b,False)]
            for j in (1,2):L.extend(gen.batch(j,amount//2,amp=amp))
            R=gen.batch(5,4*amount,glue=True,amp=1.)
        else:
            c=b.a[5]-10.**rng.uniform(-5.,-1.85)
            value=rng.normal()*.004*amp
            if rng.random()<.35:value=0.
            L=gen.batch(2,amount,c,value,amp)
            R=gen.batch(4,amount,c,value,amp)
        w.stats['front_ready']+=len(L);w.stats['back_ready']+=len(R)
        w.stats['families']+=1
        result.extend(match(b,L,R,w,mode))
        if result:
            yield result
            result=[]

def predicted(gen,mode,seconds):
    w=gen.w
    entries={}
    w.settime(.145)
    try:
        for family in gather(gen,mode):
            for row in family:
                cost,a,I,c,aux=row
                label=(tuple(I),c)
                if label not in entries or entries[label][0]>cost:entries[label]=row
    except Timeout:pass
    finally:w.until=w.deadline
    w.stats['retrieved_distinct']+=len(entries)
    ranked=sorted(entries.values(),key=lambda row:row[0])
    return ranked

def exact_arms(basis,K,rows,work,limit=45):
    # Compare reduced candidate rankings on actual finite-aperture sensor
    # errors. Includes all legs, all fields and the same rear surface tilt.
    work.settime(.238)
    scored=[]
    try:
        for item in rows[:limit]:
            work.check()
            cost,a,I,c,aux=item;work.stats['shortlist_seen']+=1
            x=normalized(a,I,basis.anchor)
            s,j,R=physical_config(x,I,c)
            try:
                rim=np.zeros(len(s))
                y=np.array([[K.beam(s,j,R,t,w,basis.P,rim) for w in range(3)]for t in basis.fields])
                if y[...,6].min()<=1.e-7:raise ArithmeticError('backward')
                q=np.sqrt(rim)
                for i in c:q=np.insert(q,2*i-1,q[2*i-1])
                violation=max(geometry(a,c,q,False),geometry(a,c,q,True))
                if violation>.08:raise ArithmeticError('large')
            except (ArithmeticError,ValueError):work.stats['shortlist_blocked']+=1;continue
            residual=y[...,:2]-basis.sensor
            L=np.zeros_like(basis.front);B=L.copy()
            B[...,6:8]=y[...,2:4];B[...,2]=-2.*np.log(y[...,5])
            try:score=float(lag_model(basis.P,L,B,residual))
            except ArithmeticError:continue
            err=float(np.sqrt(np.mean(np.square(residual))))
            merit=score+.2*violation+.001*err
            label=(float(merit),x,I,c,dict(rank_pred=cost,lag=score,rmse=err,aux=aux,violation=float(violation)))
            scored.append(label)
    except Timeout:pass
    finally:work.until=work.deadline
    work.stats['shortlist_pass']+=len(scored)
    return sorted(scored,key=lambda a:a[0])

def validate(key='s4ash'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    data=Anchor(key);K=Kernel();drain()
    for mode in ('matrix','moment','union','contact'):
        w=Budget(15.)
        basis=Basis(data,K,4)
        gen=Generator(basis,np.random.default_rng(31),w)
        entries=predicted(gen,mode,15.)
        cand=exact_arms(basis,K,entries,w)
        meta=[c[-1] for c in cand[:12]]
        base=float(lag_model(basis.P,basis.front,basis.back,basis.pred))
        cnt=K.drain();cnt.update(drain())
        row=dict(mode=mode,baseline_diagnostic=base,candidates=meta,stats=w.stats,cpu=w.elapsed(),count=cnt)
        print(mode,len(entries),len(cand),w.elapsed(),base,meta[:1],flush=True)
        put(ROOT/(key+'_match_'+mode+'.json'),row)
if __name__=='__main__':validate(*sys.argv[1:])
