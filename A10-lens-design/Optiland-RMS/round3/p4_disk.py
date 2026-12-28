"""Exhaustive catalogue geometry of raw-index balls and matched-budget replays.

The finite counts refer only to the glass tuples. A local optical fit of
every tuple does not certify a globally optimal prescription.
"""
from p4_cruise import *
from collections import Counter
from itertools import product as combinations_all
from scipy.stats import spearmanr

def ball(g,rho):
    d=np.linalg.norm(G[catalogue][None,:,:]-g[:,None,:],axis=2)
    opts=[catalogue[v<=rho]for v in d]
    if any(len(t)==0 for t in opts):return np.empty((0,6),int),np.empty(0)
    k=np.argmax(list(map(len,opts)))
    result=[];dist=[]
    def step(j,S,r):
        if j==6:
            D=G[opts[k]]-g[k]
            v=np.sum(D*D,axis=1)+r
            ok=v<=rho*rho
            if ok.any():
                J=np.tile(np.asarray(S),(int(ok.sum()),1))
                J[:,k]=opts[k][ok]
                result.append(J);dist.append(np.sqrt(v[ok]))
            return
        if j==k:return step(j+1,S+[0],r)
        for t in opts[j]:
            v=r+(G[t]-g[j])@(G[t]-g[j])
            if v<=rho*rho:step(j+1,S+[t],v)
    step(0,[],0.)
    I=np.vstack(result);s=np.hstack(dist);ix=np.argsort(s,kind='stable')
    return I[ix],s[ix]

def metrics(key='p4s',tag='p4ball',limit='.0032'):
    p=load_anchor(key);g=p['x'][26:].reshape(6,3)
    I,d=ball(g,float(limit))
    a=G[I].reshape(-1,18)-g.ravel()
    assert np.max(abs(np.linalg.norm(a,axis=1)-d))<1.e-13
    V=np.linalg.eigh(p['R'])[1]
    raw=a@p['r']+.5*np.einsum('ij,ij->i',a@p['R'],a)
    u=np.linalg.norm(a@V[:,4:],axis=1)
    cos=u[1:]/d[1:]
    print('total',len(I),'min compensated fraction',min(cos),'lowest other',min(raw[1:]))
    rec={}
    for rho in sorted(set([2.e-6,3.e-6,1.e-5,2.e-5,3.e-5,.0001,.0005,.001,.0015,.002,.003,float(limit)])):
        if rho>float(limit):break
        n=int(np.sum(d<=rho))

        changes=(I[:n]!=p['I'])
        k=Counter(int(j)for j in changes.sum(axis=1))
        q=dict(count=n,negative=int(np.sum(raw[:n]<-1.e-14)),by_changes=dict(k),
            choices=[int(len(np.unique(v)))for v in I[:n].T],other_min=None if n==1 else float(min(raw[1:n])))
        print('ball',rho,q['count'],q['negative'],q['choices'],q['other_min'],flush=True)
        rec[str(rho)]=q
    save('runs/'+tag+'.json',rec)
    np.savez('models/'+tag+'.npz',I=I,d=d,raw=raw,u=u,source=key)
def direct(p,ids,dz,maxlen=.75):
    base=p['x'];n=base[26:].reshape(6,3);g=G[ids]
    z=np.r_[base[:23],p['cfg']['z'][23],base[23]]
    a=np.zeros(25)
    a[1:23]=dz[:22]*S[:22];a[24]=dz[22]*S[22]
    if max(abs(dz))<maxlen:
        return qc.pack(z+a,g)
    # finite d-power transport; scale only the remaining bending component
    diff=g[:,1]-n[:,1]
    a[:12]+=z[:12]*np.repeat(diff/(n[:,1]-1),2)
    a[12:23:2]-=z[12:23:2]*diff/n[:,1]
    y=qc.pack(z+a*maxlen/max(abs(dz)),n)
    y[25:]=qc.h[ids].ravel()
    return y

def proxy(source,keys,out,limit='0.0032'):
    d=np.load('models/'+source+'.npz');I=d['I'][d['d']<=float(limit)]
    t0=time.monotonic();data=[];Z=[];counts=[];shots=[]
    for name in keys.split(','):
        p=load_anchor(name);sw=switches(p)
        delta=G[I].reshape(-1,18)-p['x'][26:]
        raw=p['f']+delta@p['r']+.5*np.einsum('ij,ij->i',delta@p['R'],delta)
        zz=delta@p['Z'].T
        sweep=[];t1=time.monotonic()
        for dn in delta:sweep.append(sw.compute(dn))
        info,dz=map(np.asarray,zip(*sweep))
        valid=np.isfinite(dz).all(1)
        est=p['f']+info[:,1]
        X=np.column_stack((raw,est,np.max(abs(zz),axis=1),info[:,3:9]))

        shots.append(time.monotonic()-t1)
        data.append(X);counts.append(valid.sum())
        # Only store warm steps on the smaller local replay.
        if len(dz)<5500:Z.append(dz)
        print('metric',name,len(I),sum(valid),np.sum(raw<.00004550015),np.sum(est<.00004550015),min(raw),np.nanmin(est),shots[-1],flush=True)
    np.savez_compressed('models/'+out+'.npz',I=I,keys=keys.split(','),scores=data,dz=Z,records=counts,times=shots)
    print('elapsed',time.monotonic()-t0)
if __name__=='__main__':
    if sys.argv[1]=='balls':metrics(*sys.argv[2:])
    if sys.argv[1]=='proxy':proxy(*sys.argv[2:])

