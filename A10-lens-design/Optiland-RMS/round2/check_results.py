"""Verify the published files, recompute the merit and build tables without importing Optiland."""
import json,csv,math,hashlib,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
oscore=4.9069e-5
def get(p):return json.loads((ROOT/p).read_text())
def sha(p):return hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
def check(label):
 model='models/'+label
 d=get(model+'.report.json')
 if not d['eligible']:return [label,d['status'],None,None,None,None,None,None,None,None,None,None]
 assert d['engine']['mismatch']==[] and d['official'] and d['violations']==[]
 assert d['challenge']=='rms' and d['evaluator_version']=='2.1.0'
 assert d['rms_convergence']['passed'] and all(c['passed']for c in d['constraints'])
 assert len(d['ray_checks'])==45 and all(t['failed_rays']==0 and t['valid_rays']==t['launched_rays'] for t in d['ray_checks'])
 f=[r['rms_mm']*1.e3 for r in d['field_metrics']]
 M=sum((x/25.)**2 for x in f)/5
 assert math.isclose(d['score'],M,rel_tol=1e-13)
 return [label,d['status'],d['score'],math.sqrt(M)*25,(1.-d['score']/oscore)*100,d['paraxial']['f_number'],d['paraxial']['efl_mm'],*f]
def validate(label):
 report=get('models/'+label+'.report.json')
 extra=get('runs/rel_'+label+'.json')
 assert extra==report,'Repeated scoring differs: '+label
 name='models/'+label+'.optiland.json'
 if label=='bassarab':
  assert sha(name)=='dc58810f5c5faac2e073fa2309421868532e57cdcb2088fba495d58bc53c3776'
 assert report['score']<oscore
 m=get('runs/mtf_'+label+'_100.json')
 assert set(m)=={'128','256'} and all(r['failed_rays']==0 for t in m.values()for r in t['ray_checks'])
 assert m['256']['grid_delta']<.001
 spots={float(row['degrees']):float(row['rms_um'])for row in csv.DictReader((ROOT/('runs/fields_'+label+'.csv')).open())}
 delta=max(abs(spots[row['field_deg']]-row['rms_mm']*1000)for row in report['field_metrics'])
 assert delta<1.e-7
 return dict(file=name,sha256=sha(name),official_merit=report['score'],RMS_um=25*math.sqrt(report['score']),score_reduction_pct=100*(1-report['score']/oscore),valid_rays=sum(r['valid_rays']for r in report['ray_checks']),convergence_max_mm=max(report['rms_convergence']['absolute_change_mm']),max_aim_mm=max(r['maximum_stop_aim_residual_mm']for r in report['ray_checks']),independent_grid_max_error_um=delta,MTF100_mean=m['256']['mean'],MTF100_min=m['256']['min'],MTF100_max_change=m['256']['grid_delta'])
def resources():
 # These search/ablation jobs each used one GPU worker. CPU-only scoring logs
 # are allowed to overlap and therefore not included in the GPU mean.
 jobs='adtest ann11 apr atlas11 better11 bridge cold co10 co11 co12 co2 co3 co4 front full fx11 fx12 fx14 fx2 fx3 fx4 fx8 fx9 isla isla2 lat11 lat3 loc1 loc2 loc3 p11 p12 pairs ph1 pp12 pp3 pp4 scatter sp11 spbet st1 st10 st11 st12 st13 st2 st3 st4 st5 tensorfixed tensorpriced tq11 tr10 tr11 tr12 tr13 tr2 tr3 tr4 tt10 tt12 tt3 tune10 tune12 tune3 val12 val3 jc joined jp lcfull lcpair paired recall10 recall11 recall12 recall3 spacing split altbasin altpairs rear rearbond aperture'.split()
 groups={'gpu_jobs':[], 'all_monitors':[]}
 keys=['cpu_C','cpu_pct','gpu_C','gpu_pct','gpu_W','ram_GiB']
 for p in (ROOT/'runs').glob('*.csv'):
  for row in csv.DictReader(p.open()):
   try:r=[float(row[n])for n in keys]
   except (ValueError,TypeError,KeyError):continue
   groups['all_monitors'].append(r)
   if p.stem in jobs:groups['gpu_jobs'].append(r)
 summary={'gpu_jobs_included':jobs,'scope':'Machine-wide snapshots, not process attribution. Mean of recorded samples. Overlapping logs are included only in all_monitors.'}
 for group,vectors in groups.items():
  summary[group]={'samples':len(vectors)}
  for k,v in zip(keys,zip(*vectors)):
   a=sorted(v)
   summary[group][k]=dict(min=a[0],median=statistics.median(a),mean=statistics.mean(a),p95=a[int(len(a)*.95)],max=a[-1])
 return summary
if __name__=='__main__':
 labels=[p.name.split('.')[0] for p in (ROOT/'models').glob('*.report.json')]
 table=sorted((check(x) for x in labels),key=lambda r:r[2]or 1.e9)
 with (ROOT/'scores.csv').open('w',newline='')as h:
  w=csv.writer(h);w.writerow(['design','status','M','RMS_um','reduction_vs_reference_pct','f_number','EFL_mm','field_0_um','field_7_um','field_10_um','field_12_um','field_14_um']);w.writerows(table)
 out={k:validate(k) for k in ['bassarab','lah52','bright']}
 assert table[0][0]=='bassarab'
 a=resources()
 for name,d in [('verified',out),('resources',a)]:
  (ROOT/(name+'.json')).write_text(json.dumps(d,indent=2)+'\n')
 print(len(table),'evaluations;',len([t for t in table if t[2] and t[2]<oscore]),'scores below the snapshot.')
 print(json.dumps(out,indent=2));print(a['gpu_jobs']);print(a['all_monitors'])
