"""Multiplicity of the two-colour, fixed rear-height inverse.

Exact decision on the frozen F/d/C table. Heights/optical momenta are
normalised by the focal length. v is derived by the determinant, f>0.
Additional feasibility constraints are deliberately NOT imposed here.
"""
import numpy as np, json, hashlib, bisect, time,sys
from pathlib import Path
from fractions import Fraction as R
from d4_native import G,unique,names
def frame(src='d5_questall',frame=0):
    data=json.loads(Path('runs/'+src+'.json').read_text())
    return next(row['T'] for row in data['runs'] if row['frame']==frame)
def coeffs(T,nlo,nhi):
    B,b,u,v0,Z,U,_,A=map(R,T)
    v=(1+b*u)/B
    delta=B-A
    assert 0<b<1 and 0<A<B<1 and u>0 and v>1 and nlo>1
    assert b*Z-B*U>=0
    # A uniform positive bound on the difference of both columns.
    bound=(b*(1-B)-(1-B+(nhi-1)*b*u)**2/(4*u*(nlo*v-1)))/(nhi*b)
    assert bound>delta
    assert b*(delta/bound)**2<nlo
    return B,b,u,v,Z,U,A,delta,bound,v-v0
def table(tag='d5_mono',src='d5_questall',num='0'):
    t0=time.monotonic()
    T=frame(src,int(num));nlo=R('1.425');nhi=R('2.203')
    B,b,u,v,Z,U,A,d,l,dv=coeffs(T,nlo,nhi)
    H=B*u+A
    cat={}
    data=np.ascontiguousarray(G[unique],'<f8')
    for idx in map(int,unique):
        F,n,C=map(R,G[idx])
        assert F>n>C>1 and nlo<n<nhi
        e=(F-C)/(n-1)
        P=e*(u*B-(B-1)**2/(b*n))-Z
        Q=e*(1-B)/n+b*Z-B*U
        assert P>0 and Q>0 and P/H<e # sign selects only negative front
        cat[idx]=(e,n,P,Q)
    ids=sorted(cat,key=lambda i:cat[i][0])
    m=len(ids);beta=[cat[i][0]for i in ids]
    assert len(set(beta))==m==1501
    tested=0;uncertain=0;zero=0;nonmon=[];exact=[]
    mask=np.zeros((m,m),np.uint8)
    for i,idx in enumerate(ids):
        e,n,P,Q=cat[idx]
        # Need P >= H*y + d^2*y^2 / (m*Q + d*y).
        # Resolve the narrow transition band exactly. Both outer ranges
        # are strict by construction.
        j0=bisect.bisect_right(beta,P/(H+d))
        j1=bisect.bisect_left(beta,P/H)
        assert j0<=j1<=i
        mask[i,:j0]=1
        for j in range(j0,j1):
            y,r,_,_=cat[ids[j]]
            slack=P-H*y-d*d*y*y/(r*Q+d*y)
            zero+=int(slack==0)
            exact.append((abs(slack),slack,i,j))
            mask[i,j]=int(slack>=0)
        tested+=i;uncertain+=j1-j0
        if (np.diff(mask[i].astype(int))>0).any():nonmon.append(i)
    assert not np.any(np.triu(mask)) and tested==1125750
    # Verify signed margins around the boundary also for adjacent rows
    # for which the bound was strict without a full evaluation.
    extra=[]
    for i,idx in enumerate(ids):
        e,n,P,Q=cat[idx]
        for j in {bisect.bisect_right(beta,P/(H+d))-1,bisect.bisect_left(beta,P/H)}:
            if not 0<=j<i:continue
            y,r,_,_=cat[ids[j]]
            slack=P-H*y-d*d*y*y/(r*Q+d*y)
            assert (slack>0)==bool(mask[i,j])
            extra.append((abs(slack),slack,i,j))
    datahash=hashlib.sha256(data.tobytes()).hexdigest()
    assert json.loads(Path("runs/d4PupilFull_constants.json").read_text())['data_sha256']==datahash
    def sample(r):
        _,w,i,j=r
        return [names[ids[i]],names[ids[j]],float(w)]
    def quant(r):return dict(value=str(r),approx=float(r))
    counts=mask.sum(axis=1)
    summary=dict(src=src,frame=int(num),target=T,data_sha256=datahash,spectra=m,pairs=tested,
       n=[float(nlo),float(nhi)],delta=quant(d),Tmin=quant(l),v_diff=quant(dv),z_abs_max=float(d/l),
       inside=int(counts.sum()),outside=tested-int(counts.sum()),transition=uncertain,exact_equal=zero,
       count_nonmonotone=len(nonmon),fronts=int(sum(counts>0)),narrowest_transition=sample(min(exact)),
       narrowest_adjacent=sample(min(extra)),mask_sha256=hashlib.sha256(mask.tobytes()).hexdigest(),
       elapsed=time.monotonic()-t0)
    print({k:summary[k]for k in ['spectra','pairs','inside','outside','transition','exact_equal','count_nonmonotone','fronts','narrowest_transition','elapsed']},flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(summary,indent=1)+'\n')
    np.savez_compressed('runs/'+tag+'.npz',ids=np.array(ids),mask=mask)
def audit(tag='d5_monoA',src='d5_mono'):
    from d5_quint import roots,params
    meta=json.loads(Path('runs/'+src+'.json').read_text());T=np.array(meta['target'])
    a=np.load('runs/'+src+'.npz')
    ids=a['ids'];mask=a['mask']
    assert hashlib.sha256(mask.tobytes()).hexdigest()==meta['mask_sha256']
    tick=time.monotonic()
    counter=np.zeros(6,np.int64);constraints=np.zeros(7,np.int64)
    worst=0.;mn=np.inf;mx=-np.inf;examples=[]
    for lo in range(0,len(ids),14):
        i,j=np.where(np.arange(lo,min(lo+14,len(ids)))[:,None]>np.arange(len(ids))[None,:]);i+=lo
        I=np.column_stack([ids[i],ids[j]]);y=params(np.broadcast_to(T,(len(i),8)),I,1)
        r,u,c=roots(y,1,gap=True)
        counter+=np.bincount(c,minlength=6)
        if len(r):
            worst=max(worst,u[:,-1].max());mn=min(mn,u[:,3].min());mx=max(mx,u[:,3].max())
            constraints+=np.array([sum(u[:,j]<=0) for j in [0,2,4]]+[sum(u[:,1]<0),sum(u[:,3]>=0),sum(u[:,3]<=-1),sum(u[:,8]>=0)])
        mismatch=np.flatnonzero(c!=mask[i,j])
        examples.extend([[names[ids[i[k]]],names[ids[j[k]]],int(mask[i[k],j[k]]),int(c[k])]for k in mismatch[:9]])
    out=dict(src=src,elapsed=time.monotonic()-tick,root_counts=counter.tolist(),total=int(sum(counter)),
       examples=examples[:10],extreme_z=[mn,mx],bad_branch=constraints.tolist(),worst=float(worst))
    print(out,flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
    assert not examples and not constraints.any() and int(counter[1])==meta['inside']
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

