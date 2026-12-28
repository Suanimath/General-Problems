"""Direct nonlinear screening of F,d,C power-matched air-gap starts."""
from q4_spectral import *
def run(label,source='q4specA',cap='420',fine='44',gaps='13579'):
    z=np.load('models/'+source+'.npz');name=str(z['anchor'])
    a=np.load('models/'+name+'.npz');d=read('models/'+name+'.json')
    train=stages(d,((4,1.1,34),(6,7.,34),(7,23.,46),(13,140.,40),(14,2600.,22)))
    base=a['x']
    cap=int(cap);fine=int(fine)
    ids=[];X=[];src=[];retry=[];C=[];raw=[];initial=[]
    t=time.monotonic()
    for k in gaps:
        v=z['x'+k][:cap];I=z['I'+k][:cap]
        F=train[0][0];count=0;start=len(ids)
        for j,(x,i)in enumerate(zip(v,I)):
            f=F(x,1,4);cost=np.inf if f is None else np.sqrt(merit(f[0][0],f[1][0],1.))
            ratio=1.
            if f is None or cost>250.:
                for ratio in (.60,.30,.12):
                    y=x.copy();y[:25]=base[:25]+ratio*(x[:25]-base[:25])
                    f=F(y,1,4)
                    if f is not None:break
                else:continue
            else:y=x
            if ratio==1.:count+=1
            w,c=chain(y,train[:2])
            ids.append(i);X.append(w);src.append((int(k),j));retry.append(ratio);C.append(c[-1]);raw.append(cost);initial.append(y)
        if len(ids)>start:print(k,len(ids)-start,count,'coarse',min(C[start:]),'time',time.monotonic()-t,flush=True)
    I=np.asarray(ids);C=np.array(C);ind=np.array(src);retry=np.array(retry)
    good=np.isfinite(C)&(C<10.)
    rank=C.argsort()
    rank=rank[good[rank]]
    picks=list(rank[:fine])
    for k in gaps:
        q=rank[ind[rank,0]==int(k)]
        picks.extend(q[:8]);picks.extend(q[retry[q]==1.][:6])
    pick=np.unique(picks);pick=pick[np.argsort(C[pick])]
    final=[];r=[];g=[]
    for j in pick:
        y,v=chain(X[j],train[2:])
        e=train[-1][0](y,1,5)
        final.append(y)
        r.append(np.inf if e is None else np.linalg.norm(e[0][0]));g.append(-np.inf if e is None else e[1][0].min())
    mode=np.full(len(I),d['slot'])
    np.savez_compressed('models/'+label+'.npz',I=I,initial=initial,x=X,c=C,mode=mode,raw=raw,src=ind,retry=retry,
        pick=pick,final=final,r=r,g=g)
    print('count',len(I),len(pick),'original',sum(retry==1.),'elapsed',time.monotonic()-t)
    top=[]
    for j in np.argsort(r):
        idx=pick[j]
        if len(top)<8:print(idx,ind[idx],retry[idx],r[j],g[j],desc(I[idx]))
        top.append(dict(idx=int(idx),key=ind[idx].tolist(),ratio=float(retry[idx]),spot=float(r[j]),slack=float(g[j]),
                        ids=desc(I[idx])))
    save('runs/'+label+'.json',dict(source=source,anchor=name,cap=cap,coarse=len(I),fine=len(pick),original=int(sum(retry==1.)),
         elapsed=time.monotonic()-t,top=top[:20]))
if __name__=='__main__':run(*sys.argv[1:])
