"""Enumerate nearby glass tuples and re-solve the geometry multiplier
system for each retained spectrum, including absorption. Nothing from the
continuous design is exported until it is a genuine catalogue choice.
"""
from s4_round import *
from scipy.spatial import cKDTree

def support(job,x,width,unlock,eta):
    spectra=x[35:59].reshape(8,3)
    options=[]
    for j in range(8):
        if job.lock[j]:
            options.append([job.I[j]])
            continue
        cost=np.sum((coords[known]-spectra[j])**2,axis=1)+eta*np.sum((alpha[known]-alpha[job.I[j]])**2,axis=1)
        keys=[];seen=set()
        for i in known[np.argsort(cost)]:
            h=tuple(np.r_[coords[i],alpha[i]].round(9))
            if h in seen:continue
            keys.append(int(i));seen.add(h)
            if (not unlock and len(keys)==1 and np.linalg.norm(h[:3]-spectra[j])<1.e-5):break
            if len(keys)>=width:break
        options.append(keys)
    return options

def chunks(choices,amount=7500):
    q=itertools.product(*choices)
    while True:
        ids=list(itertools.islice(q,amount))
        if not ids:break
        yield np.asarray(ids)

def feature(I):
    return np.concatenate((coords[I],alpha[I]),axis=-1)
def best(f,k):
    if len(f)<=k:return np.argsort(f)
    ix=np.argpartition(f,k-1)[:k]
    return ix[np.argsort(f[ix])]

def pool(t,x,job,d,v,width,cnt):
    store=[];v=np.asarray(v)
    for penalty in [1.e-6,1.6e-5]:
        Q,D,S,Q0=profile(t,penalty)
        mask=(S[:,0]<.5)
        sel=S[mask]
        for I in chunks(d):
            a=np.column_stack((np.ones(len(I)),(feature(I)-v).reshape(-1,48)))
            f=np.einsum('ij,ij->i',a,a@Q)
            risk=np.max(abs(a@D.T)/SCALES[t[4][:32]],axis=1)
            err=np.minimum(a@sel.T,0.)
            denial=np.sum(err*err,axis=1)
            e=np.einsum('ij,ij->i',a[:,1:],a[:,1:])
            for factor in (1.e-6,.0003):
                score=f+factor*denial+2.e-6*risk**2+1.e-6*e
                idx=best(score,cnt)
                store.extend((score[k],tuple(I[k]),penalty,factor)for k in idx)
    used=set();keep=[]
    for l in (1.e-6,1.6e-5):
        for fac in (1.e-6,.0003):
            n=0
            for cost,I,k,o in sorted(store):
                if k!=l or o!=fac or I in used:continue
                used.add(I);keep.append(I);n+=1
                if n>=cnt:break
    return np.array(keep)


def solve_tuples(t,I,v,job,x):
    H,h,s,J,perm,f=t
    mem=[]
    for di in I:
        b=(feature(di)-v).ravel()
        rhs=h[:32]+H[:32,32:]@b
        g=s+J[:,32:]@b
        for shift in [2.e-6,1.5e-5,2.e-4]:
            A=H[:32,:32]+np.diag(shift/SCALES[perm[:32]]**2)
            step,mu,diag=qp(A,rhs,g,J[:,:32],report=True)
            if diag['minimum']<-2.e-6 or diag['complementarity']>1.e-8:continue
            r=np.r_[step,b]
            value=f+(h+.5*r@H)@r
            risk=max(abs(step)/SCALES[perm[:32]])
            cost=value+2.e-6*risk**2+2.e-6*(b@b)
            diff=np.zeros_like(x);diff[perm[:32]]=step
            if not np.isfinite(cost):continue
            mem.append((di,cost,value,risk,diag['minimum'],shift,diff,diag))
    out=[];seen=set()
    for a in sorted(mem,key=lambda q:q[1]):
        q=tuple(a[0])
        if q in seen:continue
        out.append(a);seen.add(q)
    return out

def proposals(src,name,width='9',count='50',unlock='0'):
    tick=time.monotonic()
    p=np.load('models/'+src+'.npz')
    ref=json.loads(Path('runs/'+src+'.json').read_bytes())['key']
    job,x=setup(ref,p['lock'],gridstep=.25,X=p['x'],I=p['I'])
    t=tangent(job,x,5,6,False)
    d=support(job,x,int(width),int(unlock),45.)
    volume=np.prod([len(k) for k in d])
    v=np.column_stack((x[35:59].reshape(8,3),alpha[job.I]))
    print('volume',volume,'lengths',list(map(len,d)),'ref',ref,t[-1],min(t[2]),flush=True)
    select=pool(t,x,job,d,v,int(width),int(count))
    print('selected',len(select),'time',time.monotonic()-tick,flush=True)
    out=solve_tuples(t,select,v,job,x)
    print('solved',len(out),'time',time.monotonic()-tick,flush=True)
    if not out:raise ValueError('no accurate local KKT')
    I=np.array([a[0]for a in out]);info=np.array([a[1:6]for a in out]);dz=np.stack([a[6]for a in out])
    np.savez('models/'+name+'.npz',base=x,I=I,d=dz,info=info,ref=ref,slot=job.slot,source=src)
    with open('runs/'+name+'_proposals.csv','w',newline='')as f:
        w=csv.writer(f)
        w.writerow(['row','metric','estimate','scaled_max_move','predicted_min_slack','lambda']+['glass_'+str(i+1)for i in range(8)])
        for k,z in enumerate(I):w.writerow([k,*info[k],*[names[j]for j in z]])
    doc=dict(src=src,base=t[-1],volume=int(volume),lengths=list(map(len,d)),first=len(select),retained=len(out),kkt=[r[7]for r in out],
        best_estimate=info[0,1],actual=False,method='Conditional active-set projections with exact catalogue dispersion and absorption steps.')
    Path('runs/'+name+'_summary.json').write_text(json.dumps(doc,indent=1,allow_nan=False)+'\n')
    for k in range(min(3,len(I))):print(k,info[k].tolist(),[names[j]for j in I[k]],flush=True)
if __name__=='__main__':proposals(*sys.argv[1:])

