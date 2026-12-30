"""Suite entry points. All optical runs here are single-worker CPU or
the existing GPU harness with GPUQ managed by the primary researcher.
"""
import d5gc_profile as curve
import d5gc_seeds as gen
from d5gc_profile import *
import d5gc_focus
METHODS=['static','dline','parity','dual','FC','GC','p0','p1','p1fc','p16','mono','mix','shrink','grow','h1','h1fc']
def produce(tag='d5gc_curves',keys='d5_bestApex,r3fit90103,r3fit90172',count='1800',include='mixed',
            seed='74398',cap='64',slot='front',which='-'):
    old=gen.methods
    profiles={
        'p0':('id',False,'full',0.,1.),'p1':('id',False,'full',1.,1.),
        'p1fc':('id',True,'full',1.,1.),'p16':('id',False,'full',16.,1.),
        'mono':('id',False,'G',1.,1.),'mix':('id',False,'trade',1.,1.),
        'shrink':('id',True,'full',1.,.98),'grow':('id',True,'full',1.,1.02),
        'h1':('GCpower',False,'full',1.,1.),'h1fc':('GCpower',True,'full',1.,1.),
        'h2fc':('GCequal',True,'full',1.,1.),'colour':('id',True,'C',1.,1.)}
    def strategy(t,L,key):
        if key not in profiles:return old(t,L,key)
        p,fc,mode,pen,ratio=profiles[key]
        return curve.profile(t,L,p,fc,mode,pen,slot=='tangent',ratio)
    try:
        gen.methods=strategy
        gen.run(tag,keys,','.join(METHODS)if which=='-'else which,count,seed,cap,include,slot)
    finally:gen.methods=old
    f=Path('runs/'+tag+'.json')
    v=json.loads(f.read_bytes())
    v.update(profile_digest=hashlib.sha256(Path('d5gc_profile.py').read_bytes()).hexdigest(),
              suite_digest=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    f.write_text(json.dumps(v,indent=2)+'\n')
def equal(src,tag,quota='24',modes='-',solver='4'):
    from d5gc_tail import resume
    q=int(quota);data=json.loads(Path('runs/'+src+'.json').read_bytes())
    groups=[r['group']for r in data['runs']if r['kept']>=q and (modes=='-'or r['mode']in modes.split(','))]
    assert groups
    return resume(src,tag,quota,solver,str(len(groups)),','.join(map(str,groups)),chunk=32)
def paired(src,tag,quota='32',key='d5_bestApex',modes='dline,FC,GC,p1fc',slot='10'):
    # The same real glass and stop in each arm. The joint order is by
    # the minimum pilot estimate over modes and is independent of fit.
    data=json.loads(Path('runs/'+src+'.json').read_bytes())
    f=Path('models/'+src+'.npz')
    assert hashlib.sha256(f.read_bytes()).hexdigest()==data['digest']
    a=np.load(f);opts=modes.split(',');part=[]
    for opt in opts:
        k=[r for r in data['runs']if r['key']==key and r['mode']==opt]
        assert len(k)==1
        rows=np.flatnonzero((a['group']==k[0]['group'])&(a['s']==int(slot)))
        choices={}
        for v in rows:choices.setdefault(tuple(a['I'][v]),v)
        part.append(choices)
    inter=set.intersection(*(set(t)for t in part))
    print('exact overlap',src,key,modes,len(inter),flush=True)
    if not inter:return
    order=sorted(inter,key=lambda i:(min(a['R'][j[i],0]for j in part),i))
    m=min(len(order),int(quota));order=order[:m]
    q=np.array([j[k]for j in part for k in order])
    rec=[dict(group=j,key=key,mode=o,best=float(min(a['R'][q[j*m:(j+1)*m],0])),kept=m,counts=[len(inter),m])
       for j,o in enumerate(opts)]
    z=a['I'][q].reshape(len(opts),m,2)
    assert np.array_equal(z,np.broadcast_to(z[:1],z.shape))
    out=Path('models/'+tag+'.npz')
    np.savez_compressed(out,**{k:a[k][q]for k in ('z','I','s','R','meta')},group=np.repeat(np.arange(len(opts)),m),origin=q)
    hist=dict(source=src,runs=rec,size=m,overlap=len(inter),digest=hashlib.sha256(out.read_bytes()).hexdigest())
    Path('runs/'+tag+'.json').write_text(json.dumps(hist,indent=2)+'\n')
def test():
    if not Path('runs/d5gc_focus.json').exists():d5gc_focus.test()
    if not Path('runs/d5gc_profile.json').exists():curve.verify()
    if not Path('runs/d5gc_curves.json').exists():produce()
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
