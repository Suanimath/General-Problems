"""Crosscheck the final higher-order substitutions for the full chart."""
from r3_glass import *
from r3_limitjoin import digest
from r3_oct_alts import alt_source,lower_model
from r3_freealts import free_source


def inspect(j,path,free=False):
    P=catalog();d=read(path)
    assert d['id']==j and d['pair']==P[j].tolist()and d['glass']==G[P[j]].tolist()
    assert bool(d.get('unrestricted_focus',False))==free
    assert d['origin']=='r3oct4t'and d['scale']==d['focus_scale']=='1'
    box=read('runs/r3oct4t.json');q=exact(report('r3focus'))
    assert box['frame']==d['frame'] and d['rays']==9216 and d['f0']==101.
    assert len(d['coordinates'])==7
    assert all(Q(r[0])<=x<=Q(r[1]) for r,x in zip(d['coordinates'],q))
    assert all(Q(x)>=Q(y)for x,y in zip(d['extent'],box['extent']))and len(d['extent'])==8
    text,labels=(free_source if free else alt_source)(d['degree'])
    assert d['source']==hashlib.sha256(text.encode()).hexdigest()
    assert list(map(tuple,d['exponents']))==list(map(tuple,labels))
    assert d['tail']>=0. and np.isfinite(d['tail']) and len(d['bounds'])==len(labels)
    assert all(np.isfinite(l+h) and l<=h for l,h in d['bounds'])
    assert lower_model(d)==d['analysis']
    return dict(pair=j,data=path,degree=d['degree'],digest=digest(path),
       name=[names[i]for i in P[j]],lower=d['analysis']['lower'])


def run(target='r3chart_ok',joint=None):
    P=catalog()
    m=read('runs/r3mir1_review.json')
    assert m['start']=='r3cp1'and m['origin']=='r3oct4t'and m['scale']==m['focus_scale']=='1'
    assert m['catalog']==hashlib.sha256(P.tobytes()).hexdigest()
    assert m['certificate']==digest('runs/r3cp1.npz')and m['affine_file']==digest('runs/r3mir1.npz')
    assert m['compared']==len(P)==2251500 and m['full_domain']
    assert np.array_equal(P[m['ref']],load('r3limit')[1])
    limit=m['threshold']
    assert limit==.00430065 and read('runs/r3limit_cert.json')['candidate_interval'][1]<limit
    result=[]
    for i in m['ids']:
        if i==m['ref']:continue
        files=[Path('runs/'+tag+'_'+str(i)+'.json')for tag in ('r3alta','r3altb')]
        rows=[inspect(i,str(path))for path in files if path.is_file()]
        assert any(row['lower']>limit for row in rows)
        result.extend(rows)
    assert len(set(row['pair']for row in result))==m['others']==3
    rec=dict(materials=len(P),bound=limit,reference=m['ref'],narrow=result,
             source=digest('runs/r3mir1_review.json'))
    if joint:
        path='runs/'+joint+'.json'
        s=read(path)
        assert s['input']==m['start']and s['initial']==m['certificate']
        assert s['threshold']==limit and s['complete']and s['reference']==m['ref']
        assert s['screen']==248132 and not s['remaining']
        free=[]
        for t in s['before_polynomial']:
            if t['id']==m['ref']:continue
            checks=[]
            for row in t['higher_order']:
                q=inspect(t['id'],'runs/'+row['source'],True)
                assert q['digest']==row['digest']and q['lower']==row['lower']
                checks.append(q)
            assert any(k['lower']>limit for k in checks)
            free+=checks
        assert set(q['pair']for q in free)==set(s['excluded'])
        rec.update(wide=free,unbounded=digest(path))
    Path('runs/'+target+'.json').write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
    print(target,len(P),len(result),len(rec.get('wide',[])))


if __name__=='__main__':run(*sys.argv[1:])

