"""Independent book-keeping for both exit-sphere passes. The second pass
stores the decisions of the entire tree. Reconstruct closed children without
the GPU driver or its split routine. Optical kernels require separate tests.
"""
from r3_planar import *
from r3_exit_check import exact_prefix

def digest(x):return sha256(x.tobytes()).hexdigest()
def filehash(p):return sha256(Path(p).read_bytes()).hexdigest()

def checklog(row,n):
    tally={int(k):int(v)for k,v in row['hist'].items()}
    assert sum(tally.values())==row['scheduled']==n
    assert min(tally)>=0 and tally[0]==row['survive']>=row['pairs']>0
    assert len(row['reference'])>0
    return tally[0]


def terminal(tag,P,Q0=None,raw=None):
    doc=read('runs/'+tag+'.json');data=np.load('runs/'+tag+'.npz')
    ids,X=data['ids'],data['boxes']
    assert np.array_equal(P[ids],data['pairs'])
    if Q0 is not None:assert np.array_equal(Q0,X) and np.array_equal(ids,raw)
    assert digest(X)==doc['log'][-1]['bounds_hash']
    assert len(ids)==doc['log'][-1]['survive']
    return ids,X


def verify_plane(tag,proof,P):
    ids,X=terminal(tag,P)
    j=read('runs/'+tag+'_planar.json')
    assert j['sha256']==filehash('runs/'+tag+'.npz')
    keep=(G[load(j['reference'])[1]]==G[P[ids]]).all(axis=(1,2))
    alt=np.load('runs/'+tag+'_planar.npz')
    assert np.array_equal(alt['ids'],ids[~keep])
    assert np.all(alt['reason']>0)and j['status']==np.bincount(alt['reason'],minlength=4).tolist()
    assert len(np.unique(ids[keep]))==1
    stats=read('runs/'+proof+'.json')
    assert stats['reference']==j['reference']=='r3focus' and stats['source']==tag
    assert stats['report_hash']==filehash('models/r3focus.report.json')
    assert stats['slope_margin']>0 and stats['gain_interval'][-1]<1.23e-14
    return dict(source=tag,boxes=len(ids),alternate_pairs=len(np.unique(ids[~keep])),
                residual_pairs=len(np.unique(ids[keep])),residual_boxes=int(keep.sum()),
                terminal_hash=filehash('runs/'+tag+'.npz'),proof_hash=filehash('runs/'+proof+'.json'),
                slope=stats['slope_margin'],gain=stats['gain_interval'])


def first(P):
    m,s=[read('runs/'+tag+'.json')for tag in ('r3merall','r3senall')]
    n=len(P)//2
    assert m['stride']==s['stride']==1 and m['depth']==0 and s['completed']==s['depth']==17
    assert m['shape']==s['shape']==arrays()[:5].tolist() and m['threshold']==s['threshold']==LIMIT
    assert m['omitted_reverse']==n
    assert digest(np.arange(n,dtype=np.int64))==m['log'][0]['source_hash']
    for row in m['log']:n=checklog(row,n)
    ids,X=terminal('r3merall',P)
    assert np.array_equal(ids,np.unique(ids))and len(ids)==n
    assert digest(ids)==s['initial_hash']==s['log'][0]['source_hash']
    count=0
    for row in s['log']:
        assert row['stage'] in ('cover','sensor')
        mult=1 if row['stage']=='sensor'else 2
        if mult==2:count+=n
        n=checklog(row,n*mult)
    summary=verify_plane('r3senall','r3exitproof',P)
    assert n==summary['boxes']
    summary.update(splits=count,steps=len(m['log'])+len(s['log']),
                   evaluated=sum(k['scheduled'] for k in m['log']+s['log']))
    return summary


def replay(P,tag='r3repeat'):
    d=read('runs/'+tag+'.json')
    source='runs/'+tag+'_tree.npz'
    assert filehash(source)==d['tree_hash']
    assert d['catalog_hash']==digest(G[unique])and d['pair_hash']==digest(P)
    assert d['pupil_hash']==digest(pupil()[0])
    assert d['reference']=='r3focus' and d['shape']==arrays()[:5].tolist()and d['threshold']==LIMIT
    assert d['stride']==1 and d['completed']==d['depth']==19 and d['omitted_reverse']==len(P)//2
    u=report(d['reference']);s=u['prescription']['surfaces']
    k=-1/Q(s[-1]['radius_mm']);r=d['reference_index']
    assert np.array_equal(G[P[r]],G[load(d['reference'])[1]])
    point=[1/exact(u)[7],k*Q(s[-2]['thickness_after_mm']),1+k*Q(s[-1]['thickness_after_mm'])]
    dataset=np.load(source)
    X=None;ids=np.arange(len(P)//2,dtype=np.int64)
    count=0;dead=0;hits=0
    plan=['cover','meridian','sensor']+['cover','sensor']*d['depth']
    assert [i['stage']for i in d['log']]==plan
    for j,row in enumerate(d['log']):
        key='s%02d'%j
        assert key==row['key'] and row['split']==(j>0 and row['stage']=='cover')
        if row['split']:
            cols=dataset[key+'_split']
            assert len(X)==len(cols) and set(np.unique(cols))<={0,1}
            n=len(X);p=np.arange(n);left=X[p,cols,0];right=X[p,cols,1]
            k=left+(right-left)*.5
            assert (k>=left).all()and(k<=right).all()
            X=np.concatenate([X,X]);ids=np.concatenate([ids,ids])
            X[p,cols,1]=k;X[p+n,cols,0]=k
            assert np.array_equal(X[p,cols,1],X[p+n,cols,0])
            count+=n
        assert digest(ids)==row['source_hash']
        code=dataset[key+'_codes'].astype(np.int32)
        assert digest(code)==row['status_hash']and len(code)==len(ids)
        assert {str(k):int(v) for k,v in zip(*np.unique(code,return_counts=True))}==row['hist']
        n=checklog(row,len(code))
        dead+=int(np.count_nonzero(code));hits+=len(code)
        ids=ids[code==0]
        box=dataset[key+'_boxes']
        assert box.shape==(n,3,2)and digest(box)==row['bounds_hash']
        assert np.all(np.isfinite(box)) and np.all(box[:,:,1]>=box[:,:,0])
        if X is not None:
            A=X[code==0]
            assert np.all(A[:,:,0]<=box[:,:,0])and np.all(A[:,:,1]>=box[:,:,1])
        assert len(np.unique(ids))==row['pairs']
        assert any(all(Q(float(a))<=v<=Q(float(b))for (a,b),v in zip(c,point))for c in box[ids==r])
        X=box
    terminal(tag,P,X,ids)
    stats=verify_plane(tag,'r3reproof',P)
    assert dead+len(ids)==len(P)//2+count
    stats.update(splits=count,steps=len(plan),evaluated=hits,discarded=dead,tree_hash=d['tree_hash'])
    return stats


def run():
    P=catalog();a=exact_prefix();assert len(P)==2251500
    n=len(P)//2;assert np.array_equal(P[n:],P[:n,::-1])
    doc=dict(reference='r3focus',threshold=LIMIT,ordered=len(P),excluded_by_abbe=n,
             valid_front_spectra=a,original=first(P),repeated=replay(P))
    doc['code']={p:filehash(p) for p in ('r3_box.cu','r3_exit.cu','r3_meridian.cu','r3_sensor.cu',
            'r3_cap2.cpp','r2_enclose.cpp','r3_exit_repeat.py','r3_exitproof.py',
            'r3_planar.py','r3_sensor.py','r3_meridian.py','r3_exit.py','r3_exit_audit.py')}
    print(doc['original']);print(doc['repeated'])
    Path('runs/r3exit_audit.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run()

