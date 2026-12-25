from release import complement,move
from trial import *
def values(a):
    s=score(a,ref)
    rms=np.array([q['rms_um'] for q in s['fields']])
    return np.array([s['loss'],rms.max()]),int(rms.argmax())
def fix(a,origin):
    U=complement(a)
    initial,m=values(a)
    def diff(h):
        rows=[]
        for q in U.T:
            plus,i=values(move(a,h*q))
            minus,j=values(move(a,-h*q))
            assert i==m==j
            rows.append((plus-minus)/(2*h))
        return np.array(rows).T
    g=diff(1e-5)
    norms=np.linalg.norm(g,axis=1)
    if np.min(norms)<1e-12: return dict(status='zero')
    if np.max(np.linalg.norm(diff(1e-4)-g,axis=1)/norms)>.01: return dict(status='unstable')
    unit=g/norms[:,None]
    v=-unit.sum(0)
    margin=np.linalg.norm(v)/2
    data=dict(grad=g.tolist(),margin=margin,initial=initial.tolist(),trials=[])
    if margin<1e-9: return dict(**data,status='opposite')
    v=U@v/(2*margin)
    data['direction']=v.tolist()
    for k in range(12):
        h=.2*2**-k
        b=move(a,h*v)
        z=geometry(b)
        assert abs(z['efl_mm']-efl)<1e-9
        slack=.001-np.abs(b[:,0]-origin[:,0]).max()
        data['trials'].append(dict(step=h,slack=slack,edge=z['min_edge_mm']))
        if slack<0 or z['min_edge_mm']<.02 or z['max_curvature']>.08: continue
        new,_=values(b)
        data['trials'][-1]['values']=new.tolist()
        if np.all(initial-new>np.maximum([1e-7,1e-4],.1*h*norms*margin)):
            return dict(**data,status='descent',loss=new[0],worst=new[1],lens=b.tolist(),dense=dense(b,ref))
    return dict(**data,status='failed')
if __name__=='__main__':
    out=Path('T05')
    out.mkdir(exist_ok=True)
    start=time.perf_counter()
    rows=[dict(lens=ref.tolist(),loss=score(ref,ref)['loss'])]
    for seed in range(301,331):
        d=json.load(open(f'../results/D05/{seed}.json'))
        origin=np.array(d['origin'])
        a=np.array(d['1']['lens'])
        if .001-np.abs(a[:,0]-origin[:,0]).max()<1e-10: continue
        r=fix(a,origin)
        (out/f'{seed}.json').write_text(json.dumps(r,allow_nan=False))
        if r['status']=='descent':
            rows.extend([dict(lens=q['lens'],loss=q['loss']) for q in [d['1'],r]])
        print(seed,r['status'],r.get('margin'))
    (out/'archive.json').write_text(json.dumps(dict(history=rows,pool=[],steps=500)))
    print('elapsed, peak KiB',time.perf_counter()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
