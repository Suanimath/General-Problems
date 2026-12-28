"""Convert the spectral relaxation into joint catalogue proposals.

The six coordinates per element are the three dispersion coordinates and the
three power attenuation coefficients. Eliminate the moving geometrical
variables using KKT with the active aperture, glass, spacing and field limits.
"""
from s4_lagrange import *
import itertools,csv
def tangent(job,x,n,m,continuous=True):
    v=np.r_[x,alpha[job.I].ravel()] if len(x)==59 else x
    r,g,M=state(job,v,n,m,0 if continuous else 256)
    j=np.r_[np.delete(np.arange(33),job.zero),np.stack([np.arange(35,59).reshape(8,3),np.arange(59,83).reshape(8,3)],axis=1).ravel()]
    assert len(set(j))==80
    A=r.j[:,j];H=A.T@A*.25;h=.25*(r.v@A)
    return H,h,g.v,g.j[:,j],j,val(r)

def profile(t,l=1.e-6):
    H,h,s,J,cols,f=t
    sel=np.flatnonzero(s<4.e-7)
    C=J[sel,:32];V=np.column_stack((s[sel],J[sel,32:]))
    sz=np.linalg.norm(C,axis=1)
    C=C/sz[:,None];V=V/sz[:,None]
    U,R=np.linalg.qr(C.T,'complete')
    k=np.linalg.matrix_rank(C,tol=1.e-10)
    if k!=len(C):
        from scipy.linalg import qr
        _,_,p=qr(C.T,mode='economic',pivoting=True)
        pick=p[:k];C=C[pick];V=V[pick]
        U,R=np.linalg.qr(C.T,'complete')
    N=U[:,k:]
    base=-np.linalg.lstsq(C,V,rcond=None)[0]
    K=H[:32,:32]+np.diag(l/SCALES[cols[:32]]**2)
    rhs=np.column_stack((h[:32],H[:32,32:]))+K@base
    D=base-N@np.linalg.solve(N.T@K@N,N.T@rhs)
    assert np.max(abs(C@D+V),initial=0)<1.e-7
    B=np.zeros((81,49));B[0,0]=1;B[1:33]=D;B[33:,1:]=np.eye(48)
    L=np.empty((81,81));L[0,0]=f;L[0,1:]=L[1:,0]=h/2;L[1:,1:]=H/2
    unpenalized=B.T@L@B
    L[1:33,1:33]=K/2
    Q=B.T@L@B
    # Unconstrained inactive mechanical quantities can also restrict long steps.
    nominal=np.column_stack((s,J))@B
    return Q,D,nominal,unpenalized

def proposals(t,job,x,lam,seed=39147,count=160,late=False):
    Q,D,S,Q0=profile(t,lam)
    rng=np.random.default_rng(seed)
    space=np.column_stack((coords,alpha))[known]
    start=np.column_stack((x[35:59].reshape(8,3),alpha[job.I]))
    delta=space[None,:,:]-start[:,None,:]
    idx=np.arange(48).reshape(8,6)+1
    mask=np.flatnonzero(~job.lock)
    # Alternate optical-only, optical+trust and contact-weighted solvers.
    spectra=np.linalg.norm(delta[:,:,:3],axis=2)
    cases=[]
    for a in range(4):
        H=Q.copy()
        if a in (1,3):
            near=((S[:,0]<.1)&(S[:,0]>1.e-6))
            G0=S[near].copy();G0[:,0]=0.
            active=np.linalg.norm(G0,axis=1)
            if len(G0):H+=1.e-7*(G0.T@G0)
        H[1:,1:]+=np.diag(np.tile([1.,1.,1.,.01,.01,.01],8))*(1.e-7 if a in (0,1) else 1.e-6)
        # Parallel independent randomized starts, deterministic coordinate minima.
        coord=np.argmin(spectra,axis=1)
        coord[job.lock]=np.searchsorted(known,job.I[job.lock])
        starts=np.tile(coord,(count,1))
        starts[1]=np.searchsorted(known,job.I)
        for k in mask:
            _,order=cKDTree(space[:,:3]).query(start[k,:3],k=48)
            starts[2:,k]=order[np.minimum(47,(rng.random(count-2)**2*48).astype(int))]
        z=np.column_stack([np.ones(count),delta[np.arange(8),starts].reshape(count,-1)])
        def collect():
            score=np.sum(z*(z@H),axis=1)
            quality=np.sum(z*(z@Q0),axis=1)
            risk=np.max(abs(z@D.T)/SCALES[t[4][:32]],axis=1)
            slacks=z@S.T
            for i in np.argsort(score)[:80]:
                cases.append((tuple(known[starts[i]]),score[i],quality[i],risk[i],min(slacks[i])))
        collect()
        for direction in range(6):
            for k in rng.permutation(mask):
                sl=idx[k]
                z[:,sl]=0.
                g=(2.*z)@H[:,sl]
                W=delta[k]
                y=g@W.T+np.sum((W@H[np.ix_(sl,sl)])*W,axis=1)
                if direction<2:
                    y[:,spectra[k]>(.95 if not late else 2.)]=np.inf
                z[:,sl]=W[np.argmin(y,axis=1)]
                starts[:,k]=np.argmin(y,axis=1)
            collect()
    seen=set();result=[]
    for ids,cost,raw,risk,slack in sorted(cases,key=lambda v:v[1]):
        if ids in seen:continue
        seen.add(ids)
        di=np.asarray(ids)
        a=space[np.searchsorted(known,di)]-start
        v=np.r_[1.,a.ravel()]
        assert abs(v@Q0@v-raw)<1.e-11
        d=np.zeros_like(x);d[t[4][:32]]=D@v
        result.append((cost,raw,risk,slack,di,d,lam))
    return result


def select(source,tag,extra='0'):
    start=time.monotonic()
    p=np.load('models/'+source+'.npz');ref=json.loads(Path('runs/'+source+'.json').read_text())['key']
    job,x=setup(ref,p['lock'],gridstep=.25,X=p['x'],I=p['I'])
    if extra=='1':job.lock|=(np.linalg.norm(coords[p['closest']]-x[35:].reshape(8,3),axis=1)<1.e-4)
    t=tangent(job,x,5,6,False)
    seq=[];seen=set()
    for l in (4.e-7,3.e-6,2.e-8,1.6e-5):
        rows=proposals(t,job,x,l,seed=91465,count=72)
        count=0
        for r in rows:
            key=tuple(r[4])
            if key in seen:continue
            seen.add(key);seq.append(r);count+=1
        print(l,len(rows),count,rows[0][:4],[names[k]for k in rows[0][4]],'seconds',time.monotonic()-start,flush=True)
    order=np.argsort([v[1]+5e-7*min(4,v[2])**2+3.e-5*max(0,-.002-v[3]) for v in seq])
    seq=[seq[j]for j in order]
    I=np.stack([r[4] for r in seq]);d=np.stack([r[5]for r in seq]);info=np.array([[*r[:4],r[6]]for r in seq])
    np.savez('models/'+tag+'.npz',base=x,I=I,d=d,info=info,ref=ref,slot=job.slot,source=source)
    with open('runs/'+tag+'_proposals.csv','w',newline='')as f:
        w=csv.writer(f)
        w.writerow(['row','metric','estimate','scaled_max_move','predicted_min_slack','lambda']+['glass_'+str(i+1)for i in range(8)])
        for j,a in enumerate(I):w.writerow([j,*info[j],*[names[k]for k in a]])
    print('ranked',len(seq),'time',time.monotonic()-start)
if __name__=='__main__':select(*sys.argv[1:])

