"""All 28 pair profiles on a fixed active-set model with real extinction.

The two-element samples use the same EFL and f/#, trial caps and OTF screen
as their own parent. Surrogate ranks do not constitute a physical bound.
"""
from model import *
from duty import pace
import cupy as cp
from itertools import combinations
import csv

known=json.loads(Path('runs/bulk_power.json').read_bytes())['known']
alpha=np.array([known.get(name,[np.nan]*3) for name in names])
catalogue=np.flatnonzero(np.all(np.isfinite(alpha),axis=1))
assert len(catalogue)==1485
features=np.column_stack((coords,alpha))


def seed(menu,src,layout,lam,method,ranks,tag):
    X,idx,T,Q,thickness,E,F,slot=layout
    bias=method*.000105
    active=Q.shape[1]==49
    assert active
    v=[];o=[]
    for i,j in enumerate(idx):
        H=features[menu[i]]-features[j]
        cols=np.r_[np.arange(3*i,3*i+3),np.arange(3*i+24,3*i+27)]
        y=H@Q[:,cols].T
        v.append(cp.asarray(y))
        o.append(cp.asarray(H[:,3]*thickness[i]))
    for i,j in combinations(range(8),2):
        pace(cp)
        A=v[i]+cp.asarray(Q[:,-1]);B=v[j]
        z=cp.sum(A*A,axis=1)[:,None]+2*(A@B.T)+cp.sum(B*B,axis=1)
        if bias:z+=bias*(o[i][:,None]+o[j])
        # Preserve the true minimum of this model and distinct row/column
        # minima, avoiding many near-identical materials from a single family.
        pair_set=[]
        for arr,sw in [(z,False),(z.T,True)]:
            b=cp.argmin(arr,axis=1)
            c=arr[cp.arange(len(b)),b]
            top=cp.argsort(c)[:ranks]
            data=cp.stack((top,b[top],c[top]),axis=1).get()
            for m,n,score in data:
                if sw:m,n=n,m
                pair_set.append((score,int(m),int(n)))
        pairs=sorted(set(pair_set))
        for rank,(score,m,n) in enumerate(pairs):
            new=idx.copy();new[i]=menu[i,m];new[j]=menu[j,n]
            delta=features[new]-features[idx]
            vec=np.r_[delta[:,:3].ravel(),delta[:,3:].ravel(),1.]
            step=T@vec
            estimate=np.linalg.norm(Q@vec)**2
            check=estimate+bias*(delta[:,3]@thickness)
            assert abs(score-check)<3.e-9
            r=dict(src=src,lam=lam,bias=bias,left=i+1,right=j+1,rank=rank,
                   first=names[new[i]],second=names[new[j]],estimate=estimate,metric=score,
                   max_step=np.max(abs(step)))
            yield new,step,r


def generate(src,ranks=5):
    file=np.load('models/'+src+'_absorb.npz')
    x,idx,slot,E,F=(file[k]for k in ['x','I','slot','efl','fno'])
    assert np.max(abs(file['alpha']-alpha[idx]))<1.e-12
    menu=np.stack([catalogue[catalogue!=j]for j in idx])
    thickness=np.array(json.load(open('models/'+src+'.json'))['physical'])[16:32:2]
    name='abs_'+src
    start=time.monotonic()
    print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'FP64',src,'anchor',idx,'pairs per model',28*1484**2)
    out=[];seen=set();starts=[];dx=[];values=[]
    for lam in range(3):
        T=file['T'+str(lam)];Q=file['Q'+str(lam)]
        layout=(x,idx,T,Q,thickness,E,F,slot)
        for mode in [0,1]:
            for new,step,r in seed(menu,src,layout,lam,mode,ranks,name):
                key=tuple(int(t)for t in new)
                if key not in seen and np.max(abs(step))<6.0:
                    r['row']=len(starts)
                    starts.append(key)
                    dx.append(step)
                    values.append(r['estimate'])
                    seen.add(key)
                else:r['row']=''
                out.append(r)
            print('profile',lam,'brightness bias',mode,'unique',len(starts),'best',min(r['estimate'] for r in out),'wall',round(time.monotonic()-start,1),flush=True)
    with open('runs/'+name+'_pairs.csv','w',newline='')as h:
        writer=csv.DictWriter(h,list(out[0]))
        writer.writeheader();writer.writerows(out)
    I=np.array(starts);D=np.stack(dx)
    mul=np.minimum(1.,1.3/np.maximum(.01,np.max(abs(D),axis=1)))
    Z=transfer(x[None,:33]+D*mul[:,None],np.full_like(G[I],1.65),G[I])
    # The final row is the exact unmodified geometric control.
    base=transfer(x[:33],np.full_like(G[idx],1.65),G[idx])
    assert np.max(abs(base-load(src)[0]))<1e-10
    np.savez('models/'+name+'_starts.npz',I=np.vstack([I,idx]),z=np.vstack([Z,base]),
             estimate=np.r_[values,np.nan],slot=slot,efl=E,fno=F)


if __name__=='__main__':
    for src in sys.argv[1:]:generate(src)
