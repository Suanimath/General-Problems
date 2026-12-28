"""Verify discrete proposals with reoptimized spherical geometry at the specified stop."""
from q4_stage import *
def read_designs(sources,per):
    out={}
    meta={}
    for src in sources:
        doc=read('runs/'+src+'.json');label=doc['anchor'];mode=doc['mode']
        imp=dict(np.load('models/'+src+'.npz'))
        key=(mode,label)
        if key not in meta:
            a=dict(np.load('models/'+label+'.npz'))
            meta[key]=a
        a=meta[key]
        score=imp['c'];shape=imp['M']+imp['Z']
        norm=np.linalg.norm(shape,axis=1)
        risk=score+.00015*norm**2+.00013*(imp['Z']**2).sum(1)
        j=np.unique(np.r_[np.argsort(imp['val'])[:per//2],np.argsort(risk)[:per]])
        for ix in j:
            i=imp['I'][ix];x=imp['x'][ix]
            key=(mode,*map(int,i))
            if key not in out or risk[ix]<out[key][0]:
                out[key]=(risk[ix],x,imp['ref'][ix],float(score[ix]),float(imp['terms'][ix,:3].sum()),src,ix)
    q=sorted(out,key=lambda k:out[k][0])
    I=np.array(q,dtype=int)
    risk,x,ref,pred,quad,src,num=map(np.asarray,zip(*(out[v]for v in q)))
    return dict(I=I[:,1:],mode=I[:,0],initial=x,ref=ref,pred=pred,quad=quad,src=src,num=num,risk=risk)
@lens.lru_cache(6)
def paths(mode):
    d=read('models/fixed2.json');d['slot']=int(mode)
    return stages(d,((4,.6,26),(6,5.,30),(7,28.,35),(13,110.,46),(14,3000.,40)))
def run(label,sources,per='300',fine='48'):
    t=time.monotonic();per=int(per);fine=int(fine)
    a=read_designs(sources.split(','),per)
    print('counts',len(a['I']),'per',per,'fine',fine,flush=True)
    X=[];coarse=[]
    for j,mode in enumerate(a['mode']):
        train=paths(mode)
        x=a['initial'][j]
        movement=np.linalg.norm((x-a['ref'][j])[geoid]*metric[geoid])
        delta=np.clip(2.6/max(movement,1.e-7),.3,1.)
        start=a['ref'][j]+delta*(x-a['ref'][j])
        y,c=chain(start,train[:2])
        if c[-1]>.45:
            z,w=chain(a['ref'][j],train[:2])
            if w[-1]<c[-1]:y,c=z,w
        X.append(y);coarse.append(c[-1])
        if (j+1)%150==0:print(j+1,min(coarse),round(time.monotonic()-t,2),flush=True)
    C=np.array(coarse)
    order=C.argsort()
    # Keep eight representatives per source in addition to the front of the pool.
    groups=[order[a['src'][order]==v][:8]for v in np.unique(a['src'])]
    pick=np.unique(np.r_[order[:fine],*groups])
    pick=pick[np.argsort(C[pick])]
    final=[];metric0=[];g=[]
    for n,j in enumerate(pick):
        mode=a['mode'][j];fs=paths(mode)
        v,c=chain(X[j],fs[2:4])
        v,prof=tune(v,fs[4][0],fs[4][1],fs[4][2]if n<12 else 14,damping=1.e-5,it=5)
        r=fs[4][0](v,1,5)
        final.append(v)
        if r is None:metric0.append(np.inf);g.append(-np.inf);continue
        metric0.append(float(np.linalg.norm(r[0][0])));g.append(float(r[1][0].min()))
    np.savez_compressed('models/'+label+'.npz',**a,x=X,c=C,pick=pick,final=final,r=metric0,g=g)
    print('elapsed',time.monotonic()-t)
    summary=[]
    for key in np.unique(a['src']):
        select=np.flatnonzero(a['src'][pick]==key)
        if not len(select):continue
        idx=select[np.argmin(np.array(metric0)[select])]
        j=pick[idx]
        print(key,'mode',a['mode'][j],int(sum(a['src']==key)),len(select),desc(a['I'][j]),metric0[idx],g[idx])
        summary.append(dict(src=str(key),mode=int(a['mode'][j]),coarse=int(sum(a['src']==key)),fine=len(select),
                     ids=desc(a['I'][j]),spot=metric0[idx],slack=g[idx],index=int(j)))
    save('runs/'+label+'.json',dict(sources=sources,per=per,coarse=len(C),fine=len(pick),elapsed=time.monotonic()-t,summary=summary))
if __name__=='__main__':run(*sys.argv[1:])
