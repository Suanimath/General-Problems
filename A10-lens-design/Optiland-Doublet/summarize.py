"""Audit catalogue coverage and collect the reported GPU shortlist."""
from pathlib import Path
import numpy as np
import json
from project import allpairs
from base import G,N,V,names,unique,load

def coverage():
 pairs=allpairs();info=[];batch=[];n_total=0
 for k in range(6):
  tag='grid'+str(k);loc=Path('models/'+tag+'_rough.npz')
  if not loc.exists()or not Path('models/'+tag+'.npz').exists():continue
  p=np.load(loc);q=np.load('models/'+tag+'.npz')
  n=len(p['pair'])
  assert np.array_equal(p['pair'],pairs[k::6])
  n_total+=n
  j=q['c'].argmin();ids=q['i'][j]
  info.append(dict(shard=k,nonlinear_starts=n,finite_proxy=int(np.isfinite(p['proxy']).sum()),refined_shortlist=len(q['c']),winner=[names[t]for t in ids],proxy_um=float(q['c'][j])))
  batch.append((q['z'],q['i'],q['s'],q['c']))
 summary=dict(unique_spectra=len(unique),unordered_pairs=len(pairs),low_Abbe_first_starts=n_total,complete=n_total==len(pairs),shards=info)
 print(json.dumps(summary,indent=2))
 if n_total==len(pairs):
  Path('runs/atlas.json').write_text(json.dumps(summary,indent=2)+'\n')
  z,i,s,c=(np.concatenate(a)for a in zip(*batch));order=np.argsort(c)
  np.savez('models/finalists.npz',z=z[order],i=i[order],s=s[order],c=c[order])
 return summary
if __name__=='__main__':coverage()
