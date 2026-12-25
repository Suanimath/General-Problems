from trial import *
from release import move,complement
from itertools import combinations

def common(G):
    """Closest convex combination, including all faces for three objectives."""
    candidates=[]
    for n in range(1,len(G)+1):
        for group in combinations(range(len(G)),n):
            X=G[list(group)]
            B=X[1:]-X[0]
            q=np.linalg.lstsq(B.T,-X[0],rcond=1e-12)[0]
            w=np.r_[1-q.sum(),q]
            if w.min()>=-1e-12:
                candidates.append(w@X)
    p=min(candidates,key=np.linalg.norm)
    assert np.min(G@p)>=p@p-1e-10
    return p

def values(a):
    s=score(a,ref)
    rms=np.array([q['rms_um'] for q in s['fields']])
    return np.array([s['loss'],rms.max(),rms.mean()]),int(rms.argmax())

def fix(a,origin):
    U=complement(a)
    Q=np.column_stack((Chart(a,'C').jac,U))
    np.testing.assert_allclose(Q.T@Q,np.eye(11),atol=1e-10)
    initial,m=values(a)
    def diff(h):
        rows=[]
        for q in Q.T:
            plus,i=values(move(a,h*q))
            minus,j=values(move(a,-h*q))
            if i!=m or j!=m: return None
            rows.append((plus-minus)/(2*h))
        return np.array(rows).T
    g,big=diff(1e-5),diff(1e-4)
    if g is None or big is None: return dict(status='switch')
    norms=np.linalg.norm(g,axis=1)
    if np.min(norms)<1e-12: return dict(status='zero')
    if np.max(np.linalg.norm(big-g,axis=1)/norms)>.01: return dict(status='unstable')
    G=g/norms[:,None]
    p=common(G)
    margin=np.linalg.norm(p)
    if margin<1e-10: return dict(status='opposite')
    v=-p/margin
    beta=np.linalg.norm(v[8:])
    base=G[:,:8]
    B=np.column_stack((base,G[:,8:]@(v[8:]/beta))) if beta>1e-12 else base
    nine=np.linalg.norm(common(B))
    assert abs(nine-margin)<1e-8
    data=dict(grad=g.tolist(),margin=margin,fixed=np.linalg.norm(common(base)),adaptive=nine,
              beta=beta,initial=initial.tolist(),trials=[],direction=(Q@v).tolist())
    for k in range(12):
        h=.2*2**-k
        b=move(a,h*(Q@v))
        z=geometry(b)
        assert abs(z['efl_mm']-efl)<1e-9
        slack=.001-np.abs(b[:,0]-origin[:,0]).max()
        data['trials'].append(dict(step=h,slack=slack,edge=z['min_edge_mm']))
        if slack<0 or z['min_edge_mm']<.02 or z['max_curvature']>.08: continue
        new,_=values(b)
        data['trials'][-1]['values']=new.tolist()
        if np.all(initial-new>np.maximum([1e-7,1e-4,1e-4],.1*h*norms*margin)):
            return dict(**data,status='descent',loss=new[0],worst=new[1],lens=b.tolist(),dense=dense(b,ref))
    return dict(**data,status='failed')
if __name__=='__main__':
    out=Path('T06')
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
