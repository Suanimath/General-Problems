"""Separate explicit controls and select the leading distinct catalog geometry."""
from model import *
def summarize(tag):
 assert tag.startswith('branch_')
 data=np.load('models/'+tag+'.npz')
 c=data['proxy'];score=data['screen'];meta=data['meta'];slot=int(data['slot']);origin=data['origin']
 ref=np.flatnonzero(meta[:,0]==-1)
 assert len(ref)==1;ref=int(ref[0]);same=np.all(data['I']==data['I'][ref],axis=1)
 eligible=np.isfinite(score)&(c<=c[ref]*1.05)&(meta[:,0]>=0)
 useful=np.flatnonzero(eligible)
 if not len(useful):
  print(tag,'no rankable candidates')
  Path('runs/'+tag+'_control.json').write_text(json.dumps(dict(tag=tag,slot=slot,control_score=float(score[ref]),control_proxy=float(c[ref]),prescreen_count=len(c)-1,within_5pct=0,other_materials=0),indent=2)+'\n')
  return
 ix=useful[np.argsort(score[useful])]
 best=ix[~same[ix]]
 report=dict(tag=tag,slot=slot,control_score=float(score[ref]),control_proxy=float(c[ref]),prescreen_count=len(c)-1,
    within_5pct=len(ix),other_materials=len(best),best=float(score[ix[0]]),best_distinct=float(score[best[0]]) if len(best) else None,
    median=float(np.median(score[ix])),origin_best=int(origin[ix[0]]),meta_best=meta[ix[0]].tolist())
 print(tag,report,flush=True)
 example=json.loads(Path('models/'+tag+'_0.json').read_text())
 extras={k:example[k]for k in ('contact_after_element',)if k in example}
 for j,k in enumerate((best if len(best) else ix)[:3]):
  save(tag+'_alt'+str(j),data['z'][k],data['I'][k],slot,float(data['efl']),float(data['fno']),screen=float(score[k]),
       proxy=float(c[k]),metadata=meta[k].tolist(),origin=int(origin[k]),**extras)
 Path('runs/'+tag+'_control.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
 for tag in sys.argv[1:]:summarize(tag)
