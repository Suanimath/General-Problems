"""Verify accounting, inputs, and endpoint bounds across the frozen
response calculation. Replay commands in D5_FRAME.md recompute raw tests.
This consistency pass does not re-shoot the interval screens."""
from d5_spot import *
from d5_scalecheck import runtime,tools
from fractions import Fraction as Q
def info(k):return json.loads(Path('runs/'+k+'.json').read_text())
def sha(k):return hashlib.sha256(Path(k).read_bytes()).hexdigest()
def run(tag='d5_frameaudit',root='d5_frameC',cuts='d5_spotC,d5_spotD',final='d5_otherC',end='d5_endD'):
    a,ids,I,f,aux=readset(root)
    base=a['tags'];P,cat,anchor=materials(base)
    data=info(base);bas=np.load('runs/'+base+'.npz')
    assert set(bas['ids'])==set(unique)
    e=[(Q(G[j,0])-Q(G[j,2]))/(Q(G[j,1])-1) for j in bas['ids']]
    assert len(e)==1501 and all(v>u for u,v in zip(e,e[1:]))
    assert data['pairs']==1501*1500//2==data['inside']+data['outside']
    assert data['inside']==len(cat)==a['all']==a['input']
    assert a['order']==digest(cat) and a['processed']==digest(np.arange(len(cat)))
    assert a['target']==P.tolist() and a['cmake']==hashlib.sha256(source().encode()).hexdigest()
    assert a['radial']==digest(radii())
    p=np.load('runs/'+root+'.npz')
    assert np.array_equal(p['allids'],np.arange(len(cat))) and hist(p['flags'])=={int(k):v for k,v in a['cases'].items()}
    assert a['uncertain']=={} and not np.any(p['flags']>=90)
    assert np.array_equal(cat[ids],I) and len(ids)==a['retained'] and np.all(f==[99.,101.])
    threshold=Q('.00430057285')
    assert Q(a['limit'])>threshold
    summary=dict(data=base,glass_records=len(e),total=data['pairs'],absence=data['outside'],
         root_count=data['inside'],axis=a['cases'],survive_axis=a['retained'],interval_floor=a['limit'],
         manifests=[],limit=float(threshold),reference=anchor)
    inputs=[base,root]
    for src in cuts.split(','):
        z,ids2,I2,f2,aux2=readset(src)
        assert z['source_digest']==a['archive'] and z['src']==inputs[-1] and z['tags']==base
        assert z['source_order']==digest(ids) and z['source_intervals']==digest(f)
        assert z['rows']==len(ids) and z['limit']==a['limit'] and z['target']==P.tolist()
        assert z['signature']==hashlib.sha256(joint().encode()).hexdigest()
        assert z['steps'].split(',')==[v['step']for v in z['history']]
        count=len(ids)
        for rec in z['history']:
            step=rec['step']
            expected=count*(2 if step=='a' else 1)
            flags={int(k):v for k,v in rec['flags'].items()}
            assert expected==rec['cases']==sum(flags.values())
            assert rec['remain']==flags.get(0,0) and not any(k>=90 for k in flags)
            if step!='a':
                tbl=pairs_of_nodes(int(step.split('x')[0]))
                assert digest(tbl)==rec['nodes']
            summary['manifests'].append(dict(step=step,total=expected,left=rec['remain'],pairs=rec['remaining_pairs']))
            count=rec['remain']
        assert rec['intervals']==digest(f2) and np.array_equal(cat[ids2],I2)
        assert len(ids2)==count and z['unique']==rec['remaining_pairs']==len(np.unique(ids2))
        assert np.isin(ids2,ids).all() and np.all(f2[:,0]>=99.) and np.all(f2[:,1]<=101.)
        inputs.append(src);a,ids,I,f=z,ids2,I2,f2
    t=info(final);u=info(end)
    assert t['frame']==base and t['src']==inputs[-1] and t['all_pass'] and u['src']==final
    assert u['source_digest']==sha('runs/'+final+'.json') and u['signature']==sha('d5_cartesian.py')
    assert t['ids']==[r['id']for r in t['results']]==[r['id']for r in u['results']]==np.unique(ids).tolist()
    assert u['observations']==9*len(pupil()[0]) and u['precision']>=160
    rows=[]
    for y,v in zip(t['results'],u['results']):
        j=y['id']
        assert y['index']==cat[j].tolist() and y['pair']==v['pair']==pair(cat[j])
        _,g=tools(P,cat[j])
        for k,val in g.items():assert y[k]==val,(k,val,y[k])
        assert y['status']=='ok' and y['decreasing'] and not y['increasing'] and y['clears']
        assert Q(y['lower'])>threshold and y['ends'][0]['score'][0]==y['lower']
        assert v['misses_display'] and not v['improves_display']
        assert y['lower']<=v['score'][0]<=v['score'][1]<=y['ends'][0]['score'][1]
        tmin=Q(1)
        for r in y['segments']:
            assert Q(r['rho'][0])<=tmin and Q(r['rho'][1])>tmin
            assert r['slope_per_mm'][1]<0.
            tmin=Q(r['rho'][1])
        assert tmin>=Q(101,99)
        rows.append(dict(index=j,pair=y['pair'],end=v['score'],interval_floor=y['lower'],
            slopes=[min(r['slope_per_mm'][0]for r in y['segments']),max(r['slope_per_mm'][1]for r in y['segments'])]))
    rows.sort(key=lambda r:r['end'][1])
    assert rows[0]['index']==anchor and a['limit']>rows[0]['end'][1]
    assert all(r['interval_floor']>a['limit']for r in rows[1:])
    inputs+=[final,end]
    summary.update(last=rows,unclassified=0,tools=dict(axis=info(root)['cmake'],field=a['signature'],taylor=y['program'],
          arb=u['signature']),digests={k:sha('runs/'+k+'.json') for k in inputs})
    print(summary['total'],summary['root_count'],summary['survive_axis'],len(ids),len(rows),rows[0],flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(summary,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
