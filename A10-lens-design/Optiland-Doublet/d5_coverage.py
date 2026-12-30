"""Link directed screens to the radial Taylor certificate. The full kernels
need to be run separately. Here, do not launch a new CUDA worker. Check source
and archive coherence, accounting of stages, and each final inclusion exactly.
"""
from d5_field import *
from d5_polar import read,hashf
from fractions import Fraction as Q
def run(proof='d5_bound7',last='d5_ff2',out='d5_cover7'):
    polar=read(proof)
    assert polar['proved'] and polar['lower']>0 and len(polar['charts'])==32
    assert all(x['ok'] and x['lower']>0 for x in polar['charts'])
    assert polar['model_hash']==hashf(polar['model']) and polar['direct_hash']==hashf(polar['direct'])
    poly=read(polar['model']);ceiling=Q(poly['ceiling'])
    assert ceiling>Q('0.00430057285')
    center=list(map(Q,poly['center']));size=Q(polar['radius'])
    half=[Q(v)*size for v in poly['extent']]
    inp=read(poly['system']);key=inp['key']
    assert inp['prescription']==hashlib.sha256(Path('models/'+key+'.optiland.json').read_bytes()).hexdigest()
    assert inp['sha256']==hashlib.sha256(Path('runs/'+poly['system']+'.npz').read_bytes()).hexdigest()
    assert poly['key']==key and center==refpoint(key)[:2]+[Q(1,101),refpoint(key)[3]]
    assert np.array_equal(np.load('runs/'+poly['system']+'.npz')['nodes'],pupil()[0])
    c,t,n,m,H,U=fread(key)
    assert np.all(U.l>0.) and np.all(H.l>0.)
    _,p,w,_,_,_,y,_=on_rim(c,t,n,3.,16)
    assert np.all(p.l>0.) and np.all(y.l>0.)and np.all(w.l>0.)
    dom=np.load('runs/'+poly['system']+'.npz')['domain']
    code=[source(),source(Path('d5_ax.cu').read_text()),source(Path('d5_ax.cu').read_text()+assemble())]
    sha=[hashlib.sha256(v.encode()).hexdigest() for v in code]
    path=[last]
    while True:
        r=read(path[-1])
        if r['params']['start']=='-':break
        path.append(r['params']['start'])
    path.reverse()
    stages=[];n0=1
    for i,name in enumerate(path):
        r=read(name);assert r['source']==sha[min(i,2)],name
        assert r['inputs']==inp
        X=np.load('runs/'+name+'.npz')['boxes']
        if i>1:assert Q(r['params']['ceiling'])>=ceiling
        if i:assert r['params']['start']==path[i-1]
        for j,row in enumerate(r['history']):
            assert row['before']==n0*(2 if j else 1)
            flags=row.get('flags',row.get('kept'))
            assert row['after']==flags['0'] and row['before']==sum(flags.values())
            n0=row['after']
        assert digest(X)==r['output']==row['digest'] and len(X)==n0
        stages.append([name,n0,r['output']])
    assert np.all(X[:,:,0]<=X[:,:,1])
    # Half of the focal interval on the nonphysical side of 1/101
    # is discarded using the exact rule and not its floating enclosure.
    peak=[Q(0)]*4;worst=[None]*4
    miss=0
    for rowid,row in enumerate(X):
        bad=False
        for k,((a,b),origin,radius) in enumerate(zip(row,center,half)):
            l=Q(float(a));h=Q(float(b))
            if k==2:l=max(l,Q(1,101));h=min(h,Q(1,99))
            if h<l:continue
            frac=max(origin-l,h-origin)/radius
            if frac>1:bad=True
            if frac>peak[k]:peak[k]=frac;worst[k]=rowid
        miss+=bad
    ratios=[float(x)for x in peak]
    stats=dict(stages=stages,covered=not miss,missing=miss,ratio=ratios,worst=worst,
        numerical_lower=float(ceiling),lower_fraction=str(ceiling),proof=proof,proof_hash=hashf(proof),
        method='fixed front shape, both indices, tangent stop and ideal pupil diameter, free gap, free rear lens and sensor')
    Path('runs/'+out+'.json').write_text(json.dumps(stats,indent=1)+'\n')
    print('cells',len(X),'missed',miss,'radii',ratios,'threshold',float(ceiling))
if __name__=='__main__':run(*sys.argv[1:])

