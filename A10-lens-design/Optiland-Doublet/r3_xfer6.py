"""Change both literal glasses of the six matched winners and re-optimize.
All three methods have the same catalogue, scoring, number of candidates
and corrector steps. Record exact gradient sweep counts and elapsed times.
"""
from r3_parallel import *
from duty import pace
from base import NC
PROBES=[0,1,4,24]
LABELS=['finite','tangent','order4']


def run(tag='r3xfer6',source='r3match6',repeats=5):
    index=json.loads(Path('runs/'+source+'_locked.json').read_text())
    anchors=[r['evaluation']['key']for r in index]
    assert all(v['evaluation']['eligible'] and v['final_slot']==10 for v in index)
    m=Matched()
    # Compile, set up memory pools, then alternate method order.
    for j in LABELS:
        pace(cp)
        m.get(anchors[0],j)
    cp.cuda.Stream.null.synchronize()
    times=[];labels={};t0=time.perf_counter()
    for rep in range(repeats):
        for j,key in enumerate(anchors):
            for l in range(len(LABELS)):
                label=LABELS[(l+j+rep)%len(LABELS)]
                pace(cp)
                t=time.perf_counter()
                x,i,meta=m.get(key,label)
                cp.cuda.Stream.null.synchronize()
                ms=1.e3*(time.perf_counter()-t)
                times.append(dict(rep=rep,key=key,method=label,wall_ms=ms))
                if rep:
                    y,u,previous=labels[key,label]
                    assert np.array_equal(u,i) and np.max(abs(x-y))<1.e-8
                else:labels[key,label]=x,i,meta
        print('repeat',rep,'median ms',*[round(float(np.median([t['wall_ms']for t in times
             if t['rep']==rep and t['method']==l])),4)for l in LABELS])
    rows=[];points=[];glasses=[]
    for j,key in enumerate(anchors):
        for label in LABELS:
            x,i,v=labels[key,label]
            points.append(x);glasses.append(i)
            rows.append(dict(source=key,method=label,labels=v['labels'],reverse=v.get('reverse',0),
              input_ids=[[names[t]for t in u]for u in i],positions=v['pick'],damping=float(v['damping'])))
    Z,I=map(np.concatenate,(points,glasses))
    S=np.full(len(Z),10,dtype=np.int32)
    X=[];V=[];F=[];results=[]
    for k in PROBES:
        if k==0:z=Z
        else:
            steps=[(2,.8,min(13,k))]+([(3,4.,k-13)]if k>13 else [])
            z=optimize(Z,I,S,steps,eps=MARGIN)
        x,r,v=final_check(z,I,S)
        X.append(x);V.append(v);F.append(r)
        per=COUNT*9*(len(grid(5)[0])+11*(min(13,k)*len(grid(2)[0])+max(k-13,0)*len(grid(3)[0])))
        summary=[]
        for j,row in enumerate(rows):
            sl=np.arange(COUNT*j,COUNT*(j+1));ok=sl[v[sl]<=0.]
            if not len(ok):
                summary.append(dict(eligible_native=0,final_labels=per,index=None));continue
            m=ok[np.argmin(r[ok])]
            summary.append(dict(eligible_native=len(ok),final_labels=per,index=int(m),slot=int(m%COUNT+1),
                gpu_rms=float(r[m]),pair=[names[h]for h in I[m]]))
        results.append(dict(steps=k,stats=summary))
        print('probe',k,'final labels',per,np.round([x.get('gpu_rms',np.nan)for x in summary],7))
    np.savez_compressed('models/'+tag+'.npz',start=Z,i=I,s=S,z=np.stack(X),v=np.stack(V),rms=np.stack(F),probes=PROBES)
    d=dict(device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode(),seconds=time.perf_counter()-t0,
        measurements=times,rows=rows,per_run=results,count=COUNT,efl=FIXED_F)
    Path('runs/'+tag+'.json').write_text(json.dumps(d,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:])
