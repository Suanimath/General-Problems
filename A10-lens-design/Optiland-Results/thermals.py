"""Summarize guard samples. Concurrent guards can observe the same machine interval."""
import json,csv,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
def sample(directory):
 rows=[]
 for p in (ROOT/directory/'runs').glob('*.csv'):
  if p.name.startswith(('research_preflight','research_archive','research_extract')):continue
  with p.open()as stream:
   if not stream.readline().startswith('seconds,cpu_C,cpu_pct,ram_GiB'):continue
   for row in csv.reader(stream):
    if len(row)!=10 or row[0]=='seconds':continue
    try:rows.append(tuple(map(float,row)))
    except ValueError:continue
 if not rows:return {}
 def stats(k):
  values=[r[k]for r in rows]
  return {'min':min(values),'median':statistics.median(values),'p95':round(statistics.quantiles(values,n=100)[94],2),'max':max(values)}
 return dict(n_samples=len(rows),paused_samples=sum(int(r[8])for r in rows),cpu_temp_C=stats(1),cpu_total_pct=stats(2),available_ram_GiB=stats(3),gpu_temp_C=stats(4),gpu_total_W=stats(5),gpu_free_MiB=stats(6),gpu_total_pct=stats(7))
if __name__=='__main__':
 out={d:sample(d)for d in ['Optiland-RMS/round3','Optiland-WideAngle','Optiland-Doublet']}
 for tag,v in out.items():
  if v:print(tag,v['n_samples'],v['paused_samples'],v['cpu_temp_C'],v['gpu_temp_C'],v['gpu_total_W']['max'])
 Path(__file__).resolve().with_name('telemetry.json').write_text(json.dumps(out,indent=2))
