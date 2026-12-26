"""Audit the common first set of half-lens combinations. No ray trace.
Regenerate ordered catalogue triples, compare the stored starting points and
recorded counts. No assumption of identities of later, adaptive candidates.
"""
from pathlib import Path
from argparse import ArgumentParser
import hashlib,json
from gpu_effects import analyze,digest,read,require,DATA,save
from half_pair import hm,triples

def key(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def control(folder):
    p=read(folder/'paired.json')
    e=analyze(folder)
    name=p['groups']['branch']
    conf=p['settings']
    require(p['development'] and p['training_caps_pass'],'development within limits')
    require(conf['method'] in ('left','uncompensated','scalar'),'comparable group construction')
    file=DATA/name/'search.json'
    hist=read(file)
    anchors=hist['anchors']
    first=hist['exchange'][1:1+len(anchors)]
    require(len(first)==len(anchors)>0 and hist['exchange'][0]['kind']=='start','initial projection')
    rows=[]
    for j,(a,x) in enumerate(zip(anchors,first)):
        require(x['step']==j and x['parent']==a.get('name',a.get('origin')),'anchor order')
        m=x['detail']
        r=dict(start=key(a),shared_model={k:m[k]for k in ('a','b','mu','tau','power','length','anchor','price')})
        for right,s in enumerate('ab'):
            spec=m[s]
            require(spec['right']==bool(right) and spec['mode']=='joint' and
                    spec['style']==j%4 and spec['triples']==256,'same group size')
            ids,dist,spend=triples(hm.half(a['z'],bool(right)),256,11,j%4,'joint')
            require(spend==11**3 and len(ids)==256 and len(set(map(tuple,ids)))==256,'catalogue triples')
            r[s+'_pre_filter']=key([ids.tolist(),dist.tolist()])
        r['pairs']=m['a']['valid']*m['b']['valid']
        require(r['pairs']==m['profile']['full'],'cardinality after domain tests')
        ranked=x['best']
        rows.append(dict(input=r,ranking=m['rank'],tested=m['valid'],rejected=m['rejected'],
                         kept=m['success'],corrected=m['corrected'],qp=m['nqp'],local_certificate=m['verified_model_topk'],
                         best_training=ranked[0]['value'] if ranked else None,shortlist=[v['ids']for v in ranked]))
    return dict(group=folder.name,settings=conf,anchor_sha=key(anchors),common=p['artifacts']['common'],
        caps=p['artifacts']['caps'],paired=e['paired_sha'],search=digest(file),all_charges=e['charge'],
        all_pairs=e['screened'],first_projection_pairs=sum(z['input']['pairs']for z in rows),
        first_projection=e['after_stage'].get('project'),stages=e['after_stage'],
        champion=e['primary']['joint'],rows=rows)

def matched(dest,*groups):
    out=[control(g) for g in groups]
    require(len(out)>=2 and len(set(r['group'] for r in out))==len(out),'distinct methods')
    first=out[0]
    for x in out[1:]:
        require(all(first[k]==x[k] for k in ('anchor_sha','common','caps')) and
                first['settings']['hash']==x['settings']['hash'],'shared experiment')
        require([a['input']for a in first['rows']]==[b['input']for b in x['rows']],'different first-stage input')
        a1=[p['best_training']for p in first['rows']]
        a2=[p['best_training']for p in x['rows']]
        idx=[k for k,(a,b)in enumerate(zip(a1,a2)) if a is not None and b is not None]
        compare=dict(anchor_ids=idx,lower_first=sum(a1[k]<a2[k]for k in idx),lower_this=sum(a2[k]<a1[k]for k in idx),
                   identical_first=sum(a1[k]==a2[k]for k in idx),
                   top_five_intersections=[len(set(map(tuple,y['shortlist']))&set(map(tuple,z['shortlist'])))
                           for y,z in zip(first['rows'],x['rows'])])
        x['vs_first']=compare
        print(x['group'],compare)
    save(dest/'matched.json',dict(script=digest(__file__),arms=out,initial_keys_agree=True,
      interpretation='Exact anchor and regenerated pre-filter identity, equal recorded valid counts. Filtered IDs not logged. Adaptive stages can diverge. Anchor minima are surrogate diagnostics, not independent replications.'))
    print('shared',len(first['rows']),first['first_projection_pairs'])

if __name__=='__main__':
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('out',type=Path)
    ap.add_argument('group',type=Path,nargs='+')
    args=ap.parse_args()
    matched(args.out,*args.group)
