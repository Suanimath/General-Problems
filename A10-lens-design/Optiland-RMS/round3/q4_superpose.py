"""Resolve multiple disjoint F,d,C power-preserving blocks at once.

For fixed right-side blocks, invert their transfer and use a k-d tree
over the exact left-block F and C transfer matrix and Petzval sum.
"""
from q4_spectral import *
from scipy.spatial import cKDTree
def mat(X,gap):
    return card(X,gap).reshape(len(X),3,2,2)
def link(x,l,r):
    # From just after the exit of the left block to the right block.
    z,g=unpack(x)
    assert r-l>=4
    y=np.tile(np.eye(2),(3,1,1))
    for i in range(l+2,r-1):
        n=g[i//2]
        if i>l+2:
            p=z[i]*.01*(n-1)*(-1)**i
            y[:,1]-=p[:,None]*y[:,0]
        t=z[i+12]/(np.ones(3)if i%2 else n)
        y[:,0]+=t[:,None]*y[:,1]
    return y
def inv(A):
    # Each 2 by 2 ray transfer has determinant one.
    B=A.copy()
    B[...,0,0]=A[...,1,1];B[...,1,1]=A[...,0,0]
    B[...,0,1]=-A[...,0,1];B[...,1,0]=-A[...,1,0]
    return B
def data(x,I0,src,k):
    key=str(k)
    A=src['x'+key];I=src['I'+key];C=src['q'+key]
    mask=np.any(I!=I0,axis=1)
    return dict(x=A[mask],I=I[mask],Q=C[mask],M=mat(A[mask],k),base=mat(x[None],k)[0],gap=k)
def combine(x,I0,blocks,limit):
    left=blocks[0]
    if any(len(b['I'])==0 for b in blocks):return None
    target=left['base']
    right=blocks[1:]
    for i,b in enumerate(right):
        target=b['base']@link(x,blocks[i]['gap'],b['gap'])@target
    if len(right)>1:
        j,k=np.meshgrid(np.arange(len(right[0]['I'])),np.arange(len(right[1]['I'])),indexing='ij')
        indices=np.c_[j.ravel(),k.ravel()]
    else:indices=np.arange(len(right[0]['I']))[:,None]
    cls=[]
    W=np.array([[22.,1.],[720.,18.]])[None,None]
    def vector(M,p,dt,size,w):
        return np.column_stack(((M[:,[0,2]]*W).reshape(len(M),8),w*p,.0003*dt,.00015*size))
    for w in (.025,.13):
        A=vector(left['M'],left['Q'][:,2],left['Q'][:,4],left['Q'][:,3],w)
        tree=cKDTree(A)
        top=[]
        for offset in range(0,len(indices),20000):
            ix=indices[offset:offset+20000]
            R=np.tile(np.eye(2),(len(ix),3,1,1))
            pet=0.;dt=0.;dist=0.
            for r,b in enumerate(right):
                m=ix[:,r]
                R=b['M'][m]@link(x,blocks[r]['gap'],b['gap'])@R
                pet+=b['Q'][m,2];dt+=b['Q'][m,4];dist+=b['Q'][m,3]**2
            desired=inv(R)@target
            query=vector(desired,-pet,-dt,np.zeros(len(ix)),w)
            k=3 if len(right)>1 else 10
            score,j=tree.query(query,k=min(k,len(A)),workers=1)
            if score.ndim<2:score=score[:,None];j=j[:,None]
            score=score**2+(.00015**2*dist[:,None])
            row=np.repeat(ix,j.shape[1],axis=0)
            result=np.column_stack((score.ravel(),j.ravel(),row))
            cand=np.argsort(result[:,0])[:limit*3]
            top.append(result[cand])
        H=np.vstack(top);H=H[H[:,0].argsort()]
        count={};seen=set()
        for row in H[:limit*5]:
            code=tuple(row[1:].astype(int))
            if code in seen:continue
            if count.get(code[0],0)>8 and len(right)>1:continue
            cls.append((float(row[0]),code))
            seen.add(code);count[code[0]]=count.get(code[0],0)+1
            if len(seen)>=limit:break
    order=list(dict.fromkeys(c for _,c in sorted(cls)))[:limit]
    ind=np.asarray(order,dtype=int)
    X=np.tile(x,(len(ind),1));I=np.tile(I0,(len(ind),1))
    matrix=np.tile(np.eye(2),(len(ind),3,1,1))
    for j,b in enumerate(blocks):
        idx=ind[:,j]
        X+=b['x'][idx]-x
        k=b['gap']//2
        I[:,k:k+2]=b['I'][idx,k:k+2]
    # Recompute every matrix from the assembled prescription.
    for j,b in enumerate(blocks):
        if j:matrix=link(x,blocks[j-1]['gap'],b['gap'])@matrix
        matrix=mat(X,b['gap'])@matrix
    mismatch=matrix-target
    error=float(abs(mismatch[:,1]).max())
    assert error<1.e-8
    assert np.allclose(X[:,25:],h[I].reshape(-1,18),atol=1e-10)
    wt=np.linalg.norm((mismatch*W).reshape(len(X),12),axis=1)
    count=np.prod([len(b['I']) for b in blocks])
    return X,I,ind,wt,dict(combinations=int(count),kept=len(X),nearest=float(wt.min()),max_d=error,
          changed=np.bincount(np.sum(I!=I0,axis=1),minlength=7).tolist())
def run(label,source='q4specA',cap='480'):
    z=np.load('models/'+source+'.npz');anchor=str(z['anchor']);a=np.load('models/'+anchor+'.npz')
    x=a['x'];I=a['i']
    all0={k:data(x,I,z,k)for k in (1,3,5,7,9)}
    table={};docs={}
    for key,indices in enumerate(('159','15','17','19','37','39','59'),1):
        nodes=[all0[int(i)]for i in indices]
        result=combine(x,I,nodes,int(cap)*(2 if key==1 else 1))
        if result is None:continue
        X,G,S,W,d=result;code=str(key)
        table['x'+code]=X;table['I'+code]=G;table['indices'+code]=S;table['wt'+code]=W
        docs[code]=dict(gaps=indices,**d)
        print(key,indices,d,flush=True)
    np.savez_compressed('models/'+label+'.npz',anchor=anchor,**table)
    save('runs/'+label+'.json',dict(anchor=anchor,source=source,blocks=docs))
if __name__=='__main__':run(*sys.argv[1:])
