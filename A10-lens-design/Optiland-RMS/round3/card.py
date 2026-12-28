"""Summarize released judge results, with local independent comparisons if present."""
from pathlib import Path
import math,json,hashlib,csv,sys
def digest(path):
 return hashlib.sha256(path.read_bytes()).hexdigest()
def record(key):
 d=Path('models')
 report=json.loads((d/(key+'.report.json')).read_text())
 f=d/(key+'.optiland.json')
 assert report['eligible'] and report['official'] and report['violations']==[]
 assert report['challenge']=='rms'
 val=report['score']
 C={v['name']:v['value']for v in report['constraints']}
 a=[r['rms_mm']*1e3 for r in report['field_metrics']]
 assert abs(sum((v/25.)**2 for v in a)/5-val)<1.e-16
 info=dict(key=key,M=val,RMS_um=25*math.sqrt(val),EFL_mm=C['EFL_mm'],fno=C['F_number'],BFD_mm=C['BFD_mm'],track_mm=C['total_track_mm'],edge_mm=C['minimum_edge_thickness_mm'])
 for t,v in zip([0,7,10,12,14],a):info[f'RMS_{t}_um']=v
 for k in ['cli_recheck','rim_min_um','mtf100_mean','mtf100_min','spacing_1um_valid','spacing_1um_n','spacing_1um_worst_increase_nm']:info[k]=''
 r=Path('runs')
 fn=r/('rel_'+key+'.json')
 if fn.exists():
  q=json.loads(fn.read_text())
  assert q['official'] and q['eligible'] and q['violations']==[] and abs(q['score']-val)<1.e-15
  info['cli_recheck']=q['score']
 fn=r/('rim_'+key+'.json')
 if fn.exists():info['rim_min_um']=json.loads(fn.read_text())['min_nonstop_mm']*1.e3
 fn=r/('mtf_'+key+'_100.json')
 if fn.exists() and '256'in (q:=json.loads(fn.read_text())):
  info['mtf100_mean']=q['256']['mean'];info['mtf100_min']=q['256']['min']
 fn=r/('sensitivity_'+key+'.csv')
 if fn.exists():
  with fn.open() as src:rows=[a for a in csv.DictReader(src) if a['parameter']=='spacing_um']
  ok=[a for a in rows if a['geometric_test']=='ok']
  info['spacing_1um_n']=len(rows);info['spacing_1um_valid']=len(ok)
  info['spacing_1um_worst_increase_nm']=max(float(a['change_nm']) for a in ok)
 info['sha256']=digest(f)
 return info
def main():
 keys=sys.argv[1:] or 'bassarab lah52 reserve20 fixed20 haf54 bond10 same'.split()
 if len(sys.argv)==1:
  keys.extend(k for k in ['center','tol','expect','sim2','fixed2']if Path('models/'+k+'.report.json').is_file())
 rows=sorted(map(record,keys),key=lambda row:row['M'])
 base=record('bassarab')['M']
 for row in rows:
  row['M_reduction_vs_bassarab_pct']=100*(1-row['M']/base)
  print(row['key'],row['M'],round(row['RMS_um'],10),round(row['M_reduction_vs_bassarab_pct'],5))
 with open('performance.csv','w',newline='')as f:
  out=csv.DictWriter(f,list(rows[0]));out.writeheader();out.writerows(rows)
if __name__=='__main__':main()
