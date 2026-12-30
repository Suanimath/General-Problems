"""Reconstruct the whole enumeration from the saved block manifests.
Validates identities, denominators, ordering, cut thresholds and coverage.
The interval programs themselves are separately replayable.
"""
from d5_sagfield import *
import d5_sagend as se
from fractions import Fraction as Q
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dictint(d):return {int(k):v for k,v in d.items()}
def verify(tag='d5_sagAuditB',base='d5_sagCertB',middle='d5_sagFieldB',end='d5_sagEndB',supplement=''):
    d,T,cat,ids,branches,mat,f,y=report(base)
    threshold=Q('0.00430057285')
    lim=d['limit']
    assert lim==float(threshold) and Q(np.nextafter(lim,np.inf))>threshold
    assert not d['lost'] and d['stage']=='cubic' and d['size']==0
    assert len(cat)==d['sample']==1501*1500//2
    assert d['hardware']=='CPU directed FP64'
    meta=dict(source=[base,middle,end],decimal_limit='0.00430057285',archive=[d['archive']],
          root_counts=d['counts'],total_catalog=len(cat),total_roots=d['root_total'],classes=d['cuts'],
          lost=len(d['lost']),anchor=d['anchor'],target=T.tolist(),remaining=len(ids),levels=[])
    with np.load('runs/'+base+'.npz')as a:
        order,cnt,div,cuts=[a[i]for i in ('index','counts','divisions','cuts')]
    assert np.array_equal(order,np.arange(len(cat))) and not (cnt<0).any() and cnt.max()<=3
    assert cnt.sum()==len(cuts)==d['root_total'] and hist(cuts)==dictint(d['cuts'])
    assert hist(cnt)==dictint(d['counts'])and hist(div)==dictint(d['divisions'])
    root_env=hashlib.sha256(rawsrc().encode()+T.tobytes()+cat.tobytes()+G.tobytes()+order.tobytes()
                +radii().tobytes()+str((False,lim)).encode()).hexdigest()
    assert d['block_env']==root_env
    def ok(code,arr,axis):
        allowed=[0,2,3,4,5,6,7,8]if axis else [0,10,11,95,96]
        assert np.isin(code,allowed).all(),hist(code)
        m=(code>=6)&(code<90)
        if m.any():
            lo=float(arr[m].min())
            assert Q(lo)>threshold
            return lo
    n=d['block_size'];p=k=0;mins=[]
    for b in range(0,len(cat),n):
        path=Path('runs')/(base+'_blocks')/('idx%07d.npz'%b)
        assert sha(path)==d['block_hashes'][b//n]==path.with_suffix('.sha256').read_text().strip()
        with np.load(path)as a:
            assert str(a['signature'])==root_env
            for name,r in [('ids',order),('count',cnt),('div',div)]:assert np.array_equal(a[name],r[b:b+n])
            row,col,z,status,val=[a[x] for x in ('row','col','z','status','val')]
        r0,c0=np.where(np.arange(3)[None,:]<cnt[b:b+n,None])
        assert np.array_equal(r0,row) and np.array_equal(c0,col)
        assert np.array_equal(cuts[p:p+len(row)],status)
        assert np.all((z[:,0]>0.)&(z[:,0]<z[:,1])&(z[:,1]<=T[6]))
        assert np.all((row[1:]!=row[:-1])|(z[:-1,1]<z[1:,0]))
        assert np.array_equal(z,val[:,:2])
        x=ok(status,val[:,3],True)
        if x is not None:mins.append(x)
        sel=np.flatnonzero(status==0)
        assert np.array_equal(ids[k:k+len(sel)],b+row[sel])and np.array_equal(branches[k:k+len(sel)],col[sel])
        assert np.array_equal(y[k:k+len(sel)],val[sel])
        p+=len(row);k+=len(sel)
    assert p==len(cuts)and k==len(ids) and len(d['block_hashes'])==1+b//n
    assert np.all(f==[99.,101.])and np.array_equal(mat,cat[ids])
    meta.update(blocks=len(d['block_hashes']),min_axis_cut=min(mins) if mins else None,axis_unique=len(np.unique(ids)))
    h,_,_,ids2,branches2,mat2,f2,y2=report(middle)
    assert h['src']==base and h['source_digest']==d['archive'] and h['limit']==lim and h['hardware']=='CPU FP64'
    assert h['steps'].split(',')==[r['step'] for r in h['history']]
    meta['archive'].append(h['archive'])
    for j,r in enumerate(h['history']):
        path=Path('runs')/(middle+'_blocks')/('level%03d'%j)
        assert sha(path.with_suffix('.npz'))==r['datahash']
        stage=r['step']
        sig=hashlib.sha256(json.dumps([d['archive'],h['signature'],stage,False,lim]).encode()+ids.tobytes()
                   +branches.tobytes()+f.tobytes()+y.tobytes()+pupil()[2].tobytes()+radii().tobytes()).hexdigest()
        if stage=='a':
            fnew=divide(f)
            assert np.array_equal(fnew[::2,0],f[:,0])and np.array_equal(fnew[1::2,1],f[:,1])
            assert np.array_equal(fnew[::2,1],fnew[1::2,0]) and np.all(fnew[:,1]>fnew[:,0])
            f=fnew;ids=np.repeat(ids,2);branches=np.repeat(branches,2)
            check,y=axis(T,cat[ids],f,np.repeat(y[:,:2],2,axis=0),False,lim)
        else:
            n=int(stage.split('x')[0])
            assert digest(pairs_of_nodes(n))==r['nodes']
            sig=hashlib.sha256(sig.encode()+pairs_of_nodes(n).tobytes()).hexdigest()
        with np.load(path.with_suffix('.npz'))as w:
            assert str(w['signature'])==sig
            for kind,v in [('ids',ids),('branch',branches),('f',f)]:assert np.array_equal(w[kind],v)
            flags,vals=w['flags'],w['lower']
        if stage=='a':
            assert np.array_equal(check,flags)and np.array_equal(y[:,3],vals)
        else:
            count=max(12,min(4096,12000//n))
            for b in range(0,len(ids),count):
                q=path.parent/(path.name+'_%07d.npz'%b)
                assert sha(q)==r['subhash'][b//count]
                with np.load(q)as v:
                    assert int(v['start'])==b and str(v['signature'])==sig
                    assert np.array_equal(v['flags'],flags[b:b+count])and np.array_equal(v['vals'],vals[b:b+count])
                    assert str(v['check'])==digest(np.column_stack((v['flags'],v['vals'])))
            assert len(r['subhash'])==b//count+1
        assert r['flag_hash']==digest(flags) and r['bounds_hash']==digest(vals)
        assert hist(flags)==dictint(r['classes'])and r['count']==len(ids)==len(flags)
        x=ok(flags,vals,stage=='a')
        mask=(flags==0)|(flags>=90)
        ids,branches,f,y=[z[mask]for z in (ids,branches,f,y)]
        assert len(ids)==r['remain'] and len(np.unique(ids))==r['pairs']
        assert len(np.unique(np.c_[ids,branches],axis=0))==r['remain_roots']
        meta['levels'].append(dict(stage=stage,total=len(flags),classes=r['classes'],min_score_cut=x,remaining=len(ids),
                                 inconclusive_forwarded=int(sum(flags>=90)),
                                 left=r['pairs'],roots=r['remain_roots']))
    assert all(np.array_equal(x,q)for x,q in zip([ids,branches,cat[ids],f,y],[ids2,branches2,mat2,f2,y2]))
    if supplement:
        from d5_lastcut import audit_tail
        h,ids,branches,f,y=audit_tail(supplement,middle,h,T,ids,branches,cat[ids],f,y)
        middle=supplement
        meta['source'].insert(-1,supplement);meta['archive'].append(h['archive'])
        meta['supplement']=h['summary']
    e=json.loads(Path('runs/'+end+'.json').read_text())
    assert e['source']==middle and e['source_digest']==h['archive'] and e['target']==T.tolist() and e['limit']==lim
    assert e['signature']==sha(Path('d5_cartesian.py')) and e['timecode']==sha(Path('d5_sagend.py'))
    assert e['complete'] and e['all_above']
    left=set(zip(ids.tolist(),branches.tolist()))
    meta['endpoints']=[]
    for row in e['results']:
        i,j=row['id'],row['branch'];left.remove((i,j))
        assert row['status']=='ok'and row['clears']and Q(row['lower'])>threshold and row['index']==cat[i].tolist()
        box=np.array(row['scale'])
        assert np.all(y[(ids==i)&(branches==j),:2]==box)
        assert se.isolate_shape((T,box),cat[i],raw=True)[1]==row['gap']
        segments=row['segments']
        assert segments[0]['rho'][0]<=1 and Q(segments[-1]['rho'][1])>=Q(101,99)
        for a,b in zip(segments,segments[1:]):assert a['rho'][1]>=b['rho'][0]
        if row['decreasing']:
            assert max(s['slope_per_mm'][1] for s in segments)<0. and row['lower']==row['ends'][0]['score'][0]
            assert row['endpoint']['higher'] and row['endpoint']['checked']
        elif row['increasing']:
            assert min(s['slope_per_mm'][0]for s in segments)>0. and row['lower']==row['ends'][1]['score'][0]
        else:assert row['lower']==min(s['score'][0]for s in segments)
        meta['endpoints'].append(dict(id=i,branch=j,pair=row['pair'],lower=row['lower'],decreasing=row['decreasing'],
                 slope=[min(s['slope_per_mm'][0]for s in segments),max(s['slope_per_mm'][1]for s in segments)],
                 high=row.get('endpoint')))
    assert not left
    meta['checked']=True
    print('OK',meta['total_catalog'],meta['total_roots'],meta['classes'],meta['axis_unique'],len(e['results']),min(v['lower']for v in e['results']))
    Path('runs/'+tag+'.json').write_text(json.dumps(meta,indent=1)+'\n')
if __name__=='__main__':verify(*sys.argv[1:])
