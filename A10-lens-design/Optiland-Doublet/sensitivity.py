"""One-at-a-time physical perturbations. No compensation or official eligibility claim."""
from audit import System,score
import json,csv,sys,math
from copy import deepcopy
from pathlib import Path
def describe(r):
 lens=System(r)
 fields=[lens.field(angle,12,48) for angle in (0.,1.5,3.)]
 m=score(fields)
 return dict(EFL_mm=lens.efl,EPD_mm=lens.epd,FC_mm=abs(lens.focus[0]-lens.focus[2]),rms_um=math.sqrt(m)*20.,M_detector=m)
def run(name):
 r=json.loads(Path('models/'+name+'.report.json').read_text())
 assert r['eligible']and r['official'];center=describe(r);rows=[]
 for j,s in enumerate(r['prescription']['surfaces']):
  if s['radius_mm']is None:continue
  for t in [-1.,1.]:
   for key in ('radius_mm','thickness_after_mm'):
    dr=t*(abs(s[key])*1.e-4 if key=='radius_mm'else .001)
    q=deepcopy(r);q['prescription']['surfaces'][j][key]+=dr
    a=describe(q);rows.append(dict(surface=j,changed=key,delta_mm=dr,delta_M=a['M_detector']-center['M_detector'],**a))
 dest=Path('runs/perturb_'+name+'.csv')
 with dest.open('w')as f:
  w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
 print(name,'nominal metrics',center)
 for key in ('radius_mm','thickness_after_mm'):
  h=[a for a in rows if a['changed']==key]
  print(key,'RMS range um',min(q['rms_um']for q in h),max(q['rms_um']for q in h),'max abs dM',max(abs(q['delta_M'])for q in h),'outside EFL band',sum(not 99.<=q['EFL_mm']<=101. for q in h))
if __name__=='__main__':
 for a in sys.argv[1:]:run(a)
