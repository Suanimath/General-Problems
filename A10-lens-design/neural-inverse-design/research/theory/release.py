"""Diagnostic for excluded directions, not a re-ranking of D05."""
from trial import *
from optical import paraxial
def complement(a):
    p=paraxial(a)[1][1]
    p=p/np.linalg.norm(p)
    G=np.zeros((3,len(a)))
    for j,i in enumerate((4,6,8)):
        r=min(a[i,3],a[i+1,3])
        q=np.sqrt(1-(a[i:i+2,0]*r)**2)
        G[j,i:i+2]=np.array([-1.,1.])*r*r/(q*(1+q))
    U,s,_=np.linalg.svd((np.eye(len(a))-np.outer(p,p))@G.T,full_matrices=False)
    assert s.min()>1e-8
    np.testing.assert_allclose(p@U,0,atol=1e-12)
    np.testing.assert_allclose(Chart(a,'C').jac.T@U,0,atol=1e-11)
    return U
def move(a,v):
    b=a.copy()
    b[:,0]+=1e-4*v
    z,j=paraxial(b)
    b[-1,0]+=(-1/efl-z[1])/j[1,-1]
    return b
def merit(a):
    s=score(a,ref)
    return s['loss'],s['loss']+4e-6*max(q['rms_um'] for q in s['fields'])**2
def diagnose(d):
    a=np.array(d['1']['lens'])
    origin=np.array(d['origin'])
    def slack(b):
        return .001-np.max(np.abs(b[:,0]-origin[:,0]))
    record=dict(slack=slack(a))
    if slack(a)<1e-10:
        return dict(**record,status='outside' if slack(a)<-1e-10 else 'boundary')
    U=complement(a)
    def grad(h):
        return np.array([(merit(move(a,h*q))[0]-merit(move(a,-h*q))[0])/(2*h) for q in U.T])
    g=grad(1e-5)
    norm=np.linalg.norm(g)
    change=np.linalg.norm(grad(1e-4)-g)/max(norm,1e-16)
    record.update(norm=norm,relative_change=change)
    if change>.01 or norm<1e-12: return dict(**record,status='unstable')
    v=-U@g/norm
    j0,m0=merit(a)
    record.update(direction=v.tolist(),initial=j0,initial_aug=m0,trials=[])
    for k in range(12):
        h=.2*2**(-k)
        b=move(a,h*v)
        z=geometry(b)
        assert abs(z['efl_mm']-efl)<1e-9
        record['trials'].append(dict(h=h,edge=z['min_edge_mm'],slack=slack(b)))
        if slack(b)<0 or z['min_edge_mm']<.02 or z['max_curvature']>.08: continue
        j,m=merit(b)
        record['trials'][-1].update(j=j)
        if j0-j>max(1e-7,.1*h*norm):
            return dict(**record,status='descent',loss=j,aug=m,lens=b.tolist(),dense=dense(b,ref))
    return dict(**record,status='failed')

if __name__=='__main__':
    out=Path('T04')
    out.mkdir(exist_ok=True)
    start=time.perf_counter()
    rows=[dict(lens=ref.tolist(),loss=score(ref,ref)['loss'])]
    for seed in range(301,331):
        d=json.load(open(f'../results/D05/{seed}.json'))
        r=diagnose(d)
        (out/f'{seed}.json').write_text(json.dumps(r,allow_nan=False))
        if r['status']=='descent':
            rows.extend([dict(lens=q['lens'],loss=q['loss']) for q in [d['1'],r]])
        print(seed,r['status'],r.get('norm'),r.get('relative_change'))
    (out/'archive.json').write_text(json.dumps(dict(history=rows,pool=[],steps=500)))
    print('elapsed, peak KiB',time.perf_counter()-start,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
