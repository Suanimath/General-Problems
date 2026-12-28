"""Reconcile the eight FP64 single-glass sweep outputs. Standard library only."""
from pathlib import Path
import csv, json

def collect():
    rows=[]
    for i,key in enumerate([f'pos{k}'for k in range(1,8)]+['allmix2','alllight3']):
        d=json.loads(Path('runs/'+key+'_assessment.json').read_text())
        t=d['best'][0]
        a=d['anchor']
        assert d['profiles']==1485 and d['finite']<=d['profiles']
        if i<7:
            recs=list(csv.DictReader(open(f'runs/{key}_profiles.csv')))
            assert len(recs)==1485 and len({r['glass'] for r in recs})==1485
            valid=[r for r in recs if r['finite']=='1']
            feasible=[r for r in valid if r['proxy_within_5pct']=='1']
            assert len(valid)==d['finite'] and len(feasible)==d['within_proxy_window']
            assert float(min(feasible,key=lambda r:float(r['score_128']))['score_128'])==t['score']
        rows.append(dict(source=d.get('source',d.get('start')),slot=min(i+1,8),
          total=d['profiles'],finite=d['finite'],within_window=d.get('within_proxy_window',''),
          anchor=a['glass'],anchor_loss=a.get('score',a.get('pupil_score')),anchor_rank=a['pupil_rank'],
          best=t['glass'],best_loss=t['score'],best_pre_rank=t['pre_rank'],best_post_rank=t['post_rank'],
          cutoff_coverage_of_20=d.get('early_top256_coverage_of_20',d.get('prior_top256_coverage_of_best20')),
          post_rank_correlation=d.get('post_spearman',d.get('proxy_spearman'))))
    return rows

if __name__=='__main__':
    rows=collect()
    with open('runs/position_comparison.csv','w',newline='') as out:
        writer=csv.DictWriter(out,list(rows[0]))
        writer.writeheader();writer.writerows(rows)
    print('slot, valid, kept by initial cutoff, best glass, score')
    for r in rows:print(r['slot'],r['finite'],r['cutoff_coverage_of_20'],r['best'],r['best_loss'])
    print('8 positions, anchor mix2, finite',sum(r['finite'] for r in rows[:8]),'of',1485*8)

