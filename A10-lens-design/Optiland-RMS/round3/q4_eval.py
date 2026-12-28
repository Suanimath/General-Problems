"""Measure short-listed glass choices with reoptimized shapes and no relaxed glass."""
from q4_tune import *
from q4_core import *
def route(trial,shape,route,x0):
    if trial==0:return x0.copy()
    if trial==2:return shape.copy()
    x=x0.copy()
    s=np.linalg.norm((shape[:25]-x0[:25])*metric[:25])
    x[:25]+=min(.85,1.2/max(s,1e-8))*(shape[:25]-x0[:25])
    return x
def run(tag,file,start='0',end='100000',attempt='1',cap='84'):
    begin=time.perf_counter()
    source=dict(np.load('models/'+file+'.npz'))
    start,end,attempt,cap=map(int,(start,end,attempt,cap));end=min(end,len(source['I']))
    x0,I,d=baseline('fixed2')
    work=np.arange(start,end)
    indices=source['I'][work]
    assert not len(set(names[j]for j in indices.ravel())&excluded)
    target=source['x'][work]
    paths=stages(d,((4,.55,25),(6,4.,28),(7,18.,42),(13,90.,34)))
    rows=[];costs=[];retries=[]
    for j,i in enumerate(indices):
        t0=x0.copy();t0[25:]=h[i].ravel()
        if 'ref'in source:t0[:25]=source['ref'][work[j],:25]
        x=route(attempt,target[j],paths,t0)
        x[25:]=h[i].ravel()
        y,c=chain(x,paths[:2])
        second=0
        if c[0]>=1.e8 and attempt!=0:
            y,c=chain(t0,paths[:2]);second=1
        rows.append(y);costs.append(c);retries.append(second)
        if j%200==0:print('initial',j,'min',min(u[1]for u in costs),'elapsed',time.perf_counter()-begin)
    rows=np.stack(rows);c=np.stack(costs)
    pick=c[:,1].argsort()[:cap]
    final=[]
    for a in pick:
        x,y=chain(rows[a],paths[2:])
        z=unpack_fixed(x,indices[a])
        rms,g=measure(z,indices[a],d,14)
        final.append((x,*y,rms,g))
    Y,s,t,r,g=map(np.asarray,zip(*final))
    np.savez_compressed('models/'+tag+'.npz',I=indices,x=rows,c=c,idx=work,pick=pick,final=Y,
                        r=r,g=g,intermediate=s,proxy=t,retry=np.array(retries))
    print('n',len(work),'retries',sum(retries),'fine',len(pick),'elapsed',time.perf_counter()-begin)
    for j in np.argsort(t)[:6]:
        print('rank',pick[j],desc(indices[pick[j]]),np.round([s[j],t[j],r[j],g[j]],8))
if __name__=='__main__':run(*sys.argv[1:])
