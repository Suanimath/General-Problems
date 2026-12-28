"""Report on-machine interlock samples from the final search experiments.

Samples come from the whole machine. They are recorded less often when a
worker is paused, so row counts cannot be interpreted as time fractions.
"""
from pathlib import Path
from hashlib import sha256
import json,csv,sys
from resources import partial

GROUPS={
    'all_glass_refocus':('r3dualGo*',),
    'high_Abbe_first':('r3phyRl*','r3phyRbest'),
    'joint_spectrum':('r3colourAll*','r3slopeAll*'),
    'matched_lenses':('r3widefit','r3fit90'),
    'reduced_budget':('r3n8Go*','r3eightCtrl*','r3eightTest*'),
    'balanced_selection':('r3balanceGPU*',),
    'physical_reset':('r3refractPilot','r3refractAll*','r3airGPU*'),
    'initial64':('r3v64Gpu*',)
}

def main(target='r3telemetry'):
    groups={}
    for label,globs in GROUPS.items():
        tasks={}
        for q in globs:
            for p in sorted(Path('runs').glob(q+'.csv')):
                rec=partial(p)
                if rec is None:continue
                with p.open()as f:rows=[r for r in csv.DictReader(f)if r['seconds']!='seconds']
                assert len(rows)==rec['records']
                events=[r for j,r in enumerate(rows)if r['paused']=='1'and not(j and rows[j-1]['paused']=='1')]
                rec.update(hash=sha256(p.read_bytes()).hexdigest(),pause_sequences=len(events))
                tasks[p.stem]=rec
        assert tasks
        summary={k:max(row[k]for row in tasks.values())for k in ('max_cpu_C','max_cpu_pct','max_gpu_C','max_gpu_W','max_gpu_pct')}
        summary['min_available_RAM_GiB']=min(row['min_available_RAM_GiB']for row in tasks.values())
        summary['pause_sequences']=sum(v['pause_sequences']for v in tasks.values())
        groups[label]=dict(summary=summary,attempts=tasks)
        print(label,len(tasks),summary)
    doc=dict(scope='System-wide samples during the named GPU jobs only, incl. paused intervals and retries. '
        'Logged at a lower sampling rate during holds. No time or power assigned to this process.',
        guard=sha256(Path('guard.py').read_bytes()).hexdigest(),groups=groups)
    Path('runs/'+target+'.json').write_text(json.dumps(doc,indent=2,allow_nan=False)+'\n')

if __name__=='__main__':main(*sys.argv[1:])

