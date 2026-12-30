"""Map the real stationary points of the reduced stop polynomial back to
air. Spherical boundaries are included separately, with independent ray aim.
"""
from d5_stoplaw import *
from d4_front import V
import warnings
def realroots(q):
    # Cardano in real coordinates. The resulting roots are search
    # proposals; small leading terms and cusps are checked by substitution.
    t,a,b,c,d=q.T
    out=np.full((len(q),3),np.nan)
    order=np.where(abs(a)>1.e-34)[0]
    p=b[order]/(2*a[order]);r=c[order]/(4*a[order])
    disc=r*r*.25+(p/3.)**3
    J=disc>=0
    val=-.5*r[J]-np.copysign(np.sqrt(disc[J]),r[J])
    z=np.cbrt(val)
    out[order[J],0]=z-np.divide(p[J],3*z,out=np.zeros_like(z),where=z!=0.)
    w=~J
    den=np.sqrt(-p[w]/3)
    alpha=np.arccos(np.clip(-.5*r[w]/den**3,-1.,1.))
    out[order[w]]=2*den[:,None]*np.cos((alpha[:,None]+2*np.pi*np.arange(3))/3)
    for _ in range(2):
        delta=out*(4*a[:,None]*out**2+2*b[:,None])+c[:,None]
        jac=12*a[:,None]*out**2+2*b[:,None]
        out-=np.divide(delta,jac,where=jac!=0.,out=np.zeros_like(delta))
    valid=(abs(out*(4*a[:,None]*out**2+2*b[:,None])+c[:,None])<1.e-6*(1.+abs(c[:,None])))
    der=12*a[:,None]*out**2+2*b[:,None]
    return np.where(valid,out+t[:,None],np.nan),der
def pools():
    keys='d5_allA d5_apexA d5_apexAFit d5_firstC d5_liftFit d5_sphA d5_sphAFit d5_optF d4C0 d4E0 d4IX0 d4Neg d4Rev d4TX0 d4TXF d4Union d4AB d4warm'.split()
    X=[];I=[];source=[]
    for key in keys:
        a=np.load('models/'+key+'.npz')
        if 'z' not in a or 'I'not in a:continue
        z=a['z'];ii=a['I']
        if z.ndim!=2 or z.shape[1]!=9 or ii.shape!=(len(z),2):continue
        valid=np.all(np.isfinite(z),1)&(np.max(abs(z),axis=1)<400.)
        if 'cost' in a and len(a['cost'])==len(z):valid&=a['cost']<1.e5
        valid&=(z[:,3:6].min(1)>=-1.e-8)&(abs(z[:,8])<1.1)
        X.extend(z[valid]);I.extend(ii[valid]);source.extend([(keys.index(key),j)for j in np.flatnonzero(valid)])
    x=np.array(X);i=np.array(I,int);tag=np.array(source)
    sel=np.sort(np.unique(np.column_stack([i,np.round(x[:,:6],7)]),axis=0,return_index=True)[1])
    return x[sel],i[sel],tag[sel],keys
def ranks(labels,values,keep=1):
    if not len(values):return np.array([],dtype=int)
    uid=np.unique(labels,axis=0,return_inverse=True)[1].reshape(-1)
    order=np.lexsort([values,uid]);keys=uid[order]
    idx=np.arange(len(keys))
    rank=idx-np.maximum.accumulate(np.where(np.r_[True,keys[:-1]!=keys[1:]],idx,0))
    ans=order[rank<keep];return ans[np.argsort(values[ans])]
def proposal(x,i,beta=1.):
    h,u,v,p,check,*_=rays(x,i)
    typ=reduce4(h,u,v,beta)
    t,der=realroots(typ)
    a,b=p[:,1,:2].T;aa,bb=p[:,2,:2].T
    dx=aa-a;dy=bb-b
    with np.errstate(invalid='ignore',divide='ignore'):
        frac=(b[:,None]-t*a[:,None])/(t*dx[:,None]-dy[:,None])
        position=(frac>0.)&(frac<1.)&(abs(a[:,None]+frac*dx[:,None])>.03)
    counts=np.isfinite(t).sum(1)
    valid=np.isfinite(t)&(der>=0.)
    rows=[];id0=np.arange(len(i))
    k0=np.zeros(len(i))
    for slot in [0,10,1,2,3,11]:
        s=shift(p,x,slot)
        nominal=(abs(s)<2000.)
        if slot==10:nominal&=(x[:,0]>=0.)
        if slot==11:
            cs=optical(x,i)[0][:,3]
            nominal&=(cs<=0.)
        inds=id0[nominal]
        cost=pdf(h,u,v,s,beta).sum(1)
        rows.append(np.column_stack([inds,np.full(len(inds),slot),s[inds],k0[inds]+.5,cost[inds],counts[inds],k0[inds]]))
    for j in range(3):
        inds=id0[valid[:,j]&position[:,j]]
        cost=pdf(h[inds],u[inds],v[inds],t[inds,j],beta).sum(1)
        rows.append(np.column_stack([inds,np.full(len(inds),4),t[inds,j],frac[inds,j],cost,counts[inds],der[inds,j]]))
    rows=np.vstack(rows)
    stats=dict(count=len(i),three=int(sum(counts==3)),internal=int((valid&position).sum()),
        internal_two=int(((valid&position).sum(1)==2).sum()),two_roots_one_internal=int(((counts==3)&(valid&position).any(1)).sum()))
    return rows,stats
def run(tag='d5_stops',count='160'):
    tic=time.monotonic();x,i,s,keys=pools()
    assert not Path('models/'+tag+'.npz').exists()
    meta=dict(keys=keys,source_count=len(x),trials={})
    print('inputs',len(x))
    z=[]
    for beta in [1.,.25,2.]:
        rows,stats=proposal(x,i,beta)
        meta['trials'][str(beta)]=stats
        print('stop proposals',beta,stats,flush=True)
        family=[]
        for slot in (0,10,1,2,3,4,11):
            for number in (1,3):
                sel=np.flatnonzero((rows[:,1]==slot)&(rows[:,5]==number))
                ids=rows[sel,0].astype(int)
                ranked=ranks(i[ids],rows[sel,4])
                j=sel[ranked[:int(count)]]
                if len(j):
                    family.append(dict(slot=slot,roots=number,n=len(j),minimum=float(rows[j,4].min())))
                    z.extend([list(row)+[beta]for row in rows[j]])
        stats['selected']=family
    rows=np.array(z)
    # Merge repeats only when the source and the stop position match.
    sel=np.sort(np.unique(np.round(rows[:,[0,1,3]],9),axis=0,return_index=True)[1])
    rows=rows[sel];ids=rows[:,0].astype(int)
    X=x[ids].copy();X[:,7]=rows[:,3]
    S=rows[:,1].astype(np.int32);I=i[ids]
    family=2*S+(rows[:,5]==3)
    meta['survivors']=len(X);meta['elapsed']=time.monotonic()-tic
    print('active',len(X),'internal',sum(S==4),'elapsed',meta['elapsed'])
    np.savez_compressed('models/'+tag+'.npz',z=X,I=I,s=S,group=family,trial=rows,src=s[ids])
    Path('runs/'+tag+'.json').write_text(json.dumps(meta,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

