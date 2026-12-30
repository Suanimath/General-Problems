"""Additional exclusions after the unmodified interval pass. Use only
a strictly negative necessary radicand/travel or a positive lower score
above the decimal target. Queue the rest for complete Taylor verification.
"""
from d5_subsetproof import *
from fractions import Fraction as Q
def shas(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def certify(T,ids,br,I,f,y,active,limit):
    # codes 1 physical witness, 2 subset lower bound, 0 retains this row.
    n=len(ids);res=np.zeros((n,10));res[:,1]=np.arange(n)
    b=np.flatnonzero(active)
    if len(b):
        w=witness(T,I[b],y[b,:2],f[b],24)
        yes=w[:,0]>0
        res[b[yes],0]=1
        res[b[yes],2:8]=w[yes]
        b=b[~yes]
    for k,width in [(8,1.e10),(32,.5),(128,.5),(256,.05),(1024,.01)]:
        if not len(b):break
        codes,lb=field(T,I[b],f[b],y[b],k,2,1,False,limit,subsetcode(width))
        hit=(codes==10)|(codes==11)
        q=b[hit]
        if np.any(hit):
            assert Q(float(lb[hit].min()))>Q('0.00430057285')
            res[q,0]=2;res[q,2]=k;res[q,3]=width;res[q,4]=codes[hit];res[q,5]=lb[hit]
        b=b[~hit]
    return res
def data(T,ids,br,I,f,y,anchor,limit):
    # The existing target is always retained. Cases that are not certified
    # here are all retained, regardless of the original status code.
    out=certify(T,ids,br,I,f,y,ids!=anchor,limit)
    keep=np.flatnonzero(out[:,0]==0.)
    real=out[:,0]==1.;lower=out[:,0]==2.
    h=dict(total=len(ids),cuts=hist(out[:,0].astype(int)),types=hist(out[real,2].astype(int)),
            nodes=hist(out[lower,2].astype(int)),retained=len(keep),
            remaining_roots=len(np.unique(np.column_stack([ids[keep],br[keep]]),axis=0)),
            max_negative=float(out[real,7].max()) if np.any(real) else None,
            min_bound=float(out[lower,5].min())if np.any(lower)else None)
    return out,keep,h
def tail(tag='d5_sagTailB',src='d5_sagFieldB',required='1024x2j'):
    h,T,cat,ids,br,I,f,y=report(src)
    if required!='-':assert h['history'][-1]['step']==required
    p=Path('runs/'+tag+'.npz')
    assert not p.exists()
    result,k,summary=data(T,ids,br,I,f,y,h['anchor'],h['limit'])
    assert len(k) and np.any(ids[k]==h['anchor'])
    fnames=['d5_lastcut.py','d5_subsetproof.py','d5_witness.py','d5_invalid.h']
    np.savez_compressed(p,ids=ids[k],branch=br[k],pairs=I[k],f=f[k],info=y[k],decision=result,kept=k)
    rec={u:h[u]for u in ('anchor','limit','signature','target','catalog','glass')}
    rec.update(src=src,source_digest=h['archive'],archive=shas(p),rules={x:shas(Path(x))for x in fnames},
               summary=summary,required=required,source_level=len(h['history']))
    Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
    print(tag,summary,flush=True)
def audit_tail(tag,src,h,T,ids,br,mat,f,y):
    r,_,_,ii,bb,mm,ff,yy=report(tag)
    assert r['src']==src and r['source_digest']==h['archive']and r['source_level']==len(h['history'])
    assert all(shas(Path(k))==v for k,v in r['rules'].items())
    assert r['required']==h['history'][-1]['step']
    assert all(h[k]==r[k]for k in ('anchor','limit','signature','target','catalog','glass'))
    out,k,m=data(T,ids,br,mat,f,y,h['anchor'],h['limit'])
    with np.load('runs/'+tag+'.npz')as a:
        assert np.array_equal(a['decision'],out) and np.array_equal(a['kept'],k)
    assert all(np.array_equal(v[k],q) for v,q in zip((ids,br,mat,f,y),(ii,bb,mm,ff,yy)))
    assert json.loads(json.dumps(m))==r['summary']
    assert np.array_equal(out[:,1],np.arange(len(ids))) and np.all(np.isin(out[:,0],[0.,1.,2.]))
    return r,ii,bb,ff,yy
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
