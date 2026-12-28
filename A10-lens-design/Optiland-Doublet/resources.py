"""Summarize guard samples. CPU and GPU metrics refer to the entire system."""
from pathlib import Path
import csv,json,sys
def partial(name):
 with name.open()as f:
  rows=csv.DictReader(f)
  if not rows.fieldnames or 'paused'not in rows.fieldnames:return None
  samples=[{k:float(v) for k,v in row.items()} for row in rows if row['seconds']!='seconds']
 if not samples:return None
 active=[s for s in samples if not s['paused']]
 obs={'guard_seconds':samples[-1]['seconds'],'records':len(samples),'paused_records':len(samples)-len(active)}
 for key in ['cpu_C','cpu_pct','gpu_C','gpu_W','gpu_pct']:obs['max_'+key]=max(s[key]for s in samples)
 obs.update(min_available_RAM_GiB=min(s['ram_GiB']for s in samples),
            min_free_GPURAM_MiB=min(s['gpu_free_MiB']for s in samples))
 return obs
def gather():
 alljobs={}
 for p in sorted(Path('runs').glob('*.csv')):
  stats=partial(p)
  if stats:alljobs[p.stem]=stats
 atlas={k:v for k,v in alljobs.items() if k.startswith('grid')}
 print('GPU catalogue batches',list(atlas),'guard seconds',sum(x['guard_seconds'] for x in atlas.values()))
 Path('runs/resources.json').write_text(json.dumps({'scope':'whole-machine observations, not per-process utilization','jobs':alljobs},indent=2)+'\n')
if __name__=='__main__':gather()
