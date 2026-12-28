"""Sanity checks and unmodified official evaluations of generated GPU designs."""
from r2_extended import extend
extend()
from base import *
from project import allpairs
from pathlib import Path
from hashlib import sha256
from audit import audit
from verify import export


def verify_one(tag,p,i=0,expected=128):
    A=np.load('models/'+tag+'.npz')
    assert np.array_equal(A['c'].argsort(kind='stable'),np.arange(len(A['c'])))
    assert len(A['i'])==expected
    x=A['z'][i];j=A['i'][i];s=int(A['s'][i])
    assert np.any(np.all(p==j,axis=1)) and s==10
    # Use the actual GPU prescription even if its dense rank differs.
    name=tag+'_locked'
    save(name,x,j,s,5,0.)
    export(name)
    rep=json.loads(Path('models/'+name+'.report.json').read_text())
    if rep['eligible']:
        assert rep['official'] and rep['score'] is not None
        audit(name)
    return dict(key=name,score=rep['score'],eligible=rep['eligible'],pair=[names[t]for t in j],
        uncensored_GPU_proxy_um=float(A['c'][i]),rank=i+1,violations=rep['violations'])


def check(tag):
    q=json.loads(Path('runs/'+tag+'.json').read_text())
    ref=q['source']
    ids=load(ref)[1]
    p=allpairs()
    if V[ids[0]]>V[ids[1]]:p=p[:,::-1]
    p=np.ascontiguousarray(p,dtype=np.int32)
    assert len(p)==q['n']==1125750 and sha256(p.tobytes()).hexdigest()==q['sha256']
    d=np.load('runs/'+tag+'_scan.npz')
    assert np.array_equal(d['pair'],p)
    assert np.bincount(d['code'],minlength=3).tolist()==q['branch_counts']
    assert np.array_equal(d['raw'][0,d['code']==0],d['raw'][1,d['code']==0])
    results=[]
    for arm in [0,1]:
        a=q['arms'][arm]
        b=d['raw'][arm]
        assert (b<5.).sum()==a['below_5'] and (b<2.).sum()==a['below_2']
        assert np.min(b)==a['low']
        results.append(verify_one(tag+str(arm),p))
    Path('runs/'+tag+'_locked.json').write_text(json.dumps(results,indent=2)+'\n')


def polynomial(tag):
    q=json.loads(Path('runs/'+tag+'.json').read_text())
    P=allpairs()
    ii=load(q['key'])[1]
    if V[ii[0]]>V[ii[1]]:P=P[:,::-1]
    p=P.astype(np.int32,order='C')
    assert len(p)==q['pairs']==1125750 and sha256(p.tobytes()).hexdigest()==q['sha256']
    src=np.load('runs/'+tag+'_scan.npz')
    assert np.array_equal(src['pair'],p)
    idx=src['rank']
    assert np.array_equal(np.argsort(src['estimate'],kind='stable')[:q['keep']],idx)
    seed=np.load('models/'+tag+'_seeds.npz')
    assert np.array_equal(seed['i'],p[idx])
    vals=[verify_one(tag+'_few'+str(k),p,expected=8)for k in range(3)]
    vals.append(verify_one(tag+'0',p))
    Path('runs/'+tag+'_locked.json').write_text(json.dumps(vals,indent=2)+'\n')


if __name__=='__main__':
    for t in sys.argv[1:]:
        if 'iseries' in t:polynomial(t)
        else:check(t)
