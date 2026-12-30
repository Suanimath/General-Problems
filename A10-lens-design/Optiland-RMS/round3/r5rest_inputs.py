import json
r=lambda p:json.load(open(p+'.json'))
G={**r('glass'),**r('runs/q4_catalog')['new']}
res={}
for k in ['f4n1','f4c','f4gAlt','f4n5']:
 d=r('models/'+k);q=r('models/'+k+'.report')
 p=q['prescription'];s=p['surfaces']
 res[k]=dict(id=k,phys=[1/u['radius_mm'] for u in s]+[u['thickness_after_mm'] for u in s]+[p['stop_radius_mm']],glass=d['ids'],ns=[G[i]for i in d['ids']],clear=[u['clear_radius_mm']for u in s],efl=d['efl'],fno=d['fno'],score=q['score'])
ex=set(r('excluded'));seen=set();cat={}
for k,v in G.items():
 if k not in ex and tuple(v) not in seen:cat[k]=v;seen.add(tuple(v))
assert len(cat)==1501
print(json.dumps(dict(anchors=res,cat=cat),separators=(',',':')))

