"""Reconcile local scores and count exploratory endpoints without reclassifying them."""
from hashlib import sha256
from pathlib import Path
import math,json

def load(key,group='runs'):
    return json.loads(Path(group,key+'.json').read_text())
def digest(s):
    return sha256(Path(s).read_bytes()).hexdigest()
def lens(key):
    report=load(key+'.report','models')
    v=load(key+'_verified')
    assert report['challenge']=='rms' and report['evaluator_version']=='2.1.0'
    assert report['eligible'] and report['official'] and not report['violations']
    assert v['file']==digest('models/'+key+'.optiland.json')
    assert v['report']==digest('models/'+key+'.report.json')
    assert v['score']==report['score'] and v['same_report']
    assert v['validation_rays']==57645
    assert v['minimum_separation_mm']>0 and v['full_rim']['min_nonstop_mm']>0
    assert all(w['max_rms_difference_um']<1.e-8 for w in v['independent'])
    fields=report['field_metrics']
    check=sum((f['rms_mm']/.025)**2 for f in fields)/len(fields)
    assert len(fields)==5 and abs(check-v['score'])<2.e-19
    return {'score':v['score'],'rms_um':25*math.sqrt(v['score']),'sha256':v['file']}
def probes(a,baseline):
    z=[p for p in a if p and 'rms'in p]
    best=min(z,key=lambda p:p['rms'])if z else None
    return dict(count=len(a),traced=len(z),near_reference=sum(abs(t['rms']-baseline)<1.e-6 for t in z),
                below_reference_by_1e_6_um=sum(t['rms']<baseline-1.e-6 for t in z),
                best_proxy_um=best['rms']if z else None,its_margin=best['margin']if z else None)
def rows(tags,key='rows'):
    return [r for tag in tags for r in load(tag)[key]]
def audit():
    verified={s:lens(s) for s in ['f4a','f4b','f4c']}
    base=load('fixed2.report','models')['score']
    a,b,c=verified.values()
    assert c['score']<b['score']<a['score']<base
    ref=c['rms_um']
    threshold=0.00004550015
    loc=load('f4c_local')
    assert loc['active_rank']==8 and len(loc['eigenvalues'])==17 and min(loc['eigenvalues'])>0
    assert min(loc['mu2_per_reserve'])>0 and loc['calculated']['stationarity_inf']<1.5e-11
    worst=max(r['relative_error']for r in loc['sensitivity'])
    assert worst<1.e-6
    bounds={}
    for name,pair,value in [('rule',('f4duRule75','f4duRuleReplica'),threshold),
                            ('full',('f4duFull4','f4duFullReplica'),.0000455002)]:
        s,t=pair
        assert digest('runs/'+s+'.json')==digest('runs/'+t+'.json')
        d=load(s)
        assert d['target']==c['sha256'] and d['rays']==15390 and d['rim']==name
        assert d['local']==digest('runs/f4c_local.json')
        assert d['max_fixed_point_contraction']<1 and d['max_self_map_ratio']<1
        assert d['bound'][0]>value and d['bound'][0]<c['score']
        bounds[name]=dict(width=d['width'],lower=d['bound'][0],tested_threshold=value)
    for source,replica,value in [('f4pairAbsolute','f4pairRepRule',threshold),
                                 ('f4pairAbsoluteFull','f4pairRepFull',.0000455002)]:
        d=load(source)
        assert digest('runs/'+source+'.json')==digest('runs/'+replica+'.json')
        assert d['rays']==15390 and d['target']==c['sha256']
        assert d['local']==digest('runs/f4c_local.json')
        assert d['max_fixed_point_contraction']<1 and d['max_self_map_ratio']<1
        assert d['bound'][0]>value
        surfaces=load('f4c.report','models')['prescription']['surfaces']
        units=[abs(s['radius_mm'])for s in surfaces]+[10.]*12+[6.]
        widths=d['normalized_widths']
        assert len(widths)==len(units)==25
        assert min(w*t for w,t in zip(widths,units))>=d['width']
        bounds['uniform_'+d['rim']]=dict(width_mm=d['width'],lower=d['bound'][0],tested_threshold=value)
    tangent=load('f4tangent')
    summary=tangent['summary']
    assert summary['count']==102 and summary['uniform_count']==34
    assert summary['min_uniform_score']>bounds['uniform_rule']['lower']
    assert len(tangent['rows'])==17 and all(p['extrapolated']>0. for p in tangent['rows'])
    assert max(p['relative']for p in tangent['rows'])<1.e-6
    assert summary['max_absolute_score_error']<1.e-14 and summary['min_separation_mm']>0.
    z=rows(['f4eigen'+i for i in 'ABC'],'records')
    assert {(i,s)for i in range(17)for s in (-1,1)}=={(p['mode'],p['sign'])for p in z}
    regions={'tangent':dict(records=len(z),released=probes([p['released']for p in z if 'released'in p],ref))}
    z=rows(['f4stopA'],'records')
    regions['spherical']={str(p['face']+1):p['details']['rms']for p in z if p.get('final')}
    regions['plane']={s:{str(p['face']+1):p['details']['rms']for p in load(s)['records']if p['blend']==1}for s in ('f4plA','f4plB')}
    for kind,tags in [('other_surface',['f4co'+i+'a'for i in 'ABC']),('plane_material',['f4pc'+i+'a'for i in 'AB'])]:
        x=rows(tags)
        regions[kind]=dict(started=len(x),full=probes([p for p in x if p.get('grid')==16],ref))
    for tag in ('f4triplet','f4tripletB'):
        x=load(tag)
        z=x['rows']
        regions[tag]=dict(available=len(z),finite=sum(p['start']is not None for p in z),started=len(x['indices']),
                          full=probes([p['result']for p in z if p.get('result',{}).get('stage')==2],ref),
                          max_errors=[max(p['errors'][i]for p in z)for i in range(3)])
    for i in 'AB':
        label='f4trans'+i
        x=load(label+'_start')
        z=rows([label+j for j in 'abc'])
        assert len(z)==len(x['rows'])
        regions[label]=dict(occupancies=x['anchors'],with_seed=len(set(p['j']for p in z)),started=len(z),
                            full=probes([p['result']for p in z if p['result'].get('stage')==2],ref))
    z=rows(['f4bend','f4bendAlt'],'records')
    regions['power']=dict(records=len(z),released=probes([p['release']for p in z if 'release'in p],ref))
    for i in 'AB':
        label='f4bg'+i
        x=load(label)
        z=load(label+'a')['rows']
        assert len(z)==len(x['rows'])
        regions[label]=dict(unique_proposals=x['unique'],profile_count=len(x['paths']),started=len(z),
                            full=probes([p['result']for p in z if p.get('result',{}).get('stage')==2],ref))
    for key in ('f4loopA','f4loopB'):
        z=load(key)['records']
        regions[key]=dict(total=len(z),returned=sum(p['return_success']for p in z),
                          full=probes([p['result']for p in z if p['result'].get('stage')==2],ref))
    for key in ('f4shellA','f4shellB'):
        rec=load(key)
        z=load(key+'a')['rows']
        assert len(rec['starts'])==len(z)
        regions[key]=dict(available=len(rec['rows']),started=len(z),
                          max_errors={k:max(p[k] for p in rec['rows'])for k in ('matrix','track','concentricity')},
                          full=probes([p['result']for p in z if p['result'].get('stage')==2],ref))
    output=dict(scope='Only the three exported lenses receive official local scores. Region searches use unqualified optical screens with soft constraints.',
                verified=verified,change=c['score']-base,relative_improvement=1-c['score']/base,
                worst_relative_shadow_price_error=worst,bounds=bounds,contact_probe=summary,exploratory=regions)
    Path('runs/f4_audit.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    print('local',verified,'worst',worst,'bounds',bounds)
    for k,v in regions.items():print(k,v)
if __name__=='__main__':audit()
