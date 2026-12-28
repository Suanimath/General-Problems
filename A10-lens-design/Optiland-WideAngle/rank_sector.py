"""Audit the optical shortlists against the separate 256-pupil calculations."""
import numpy as np
from pathlib import Path
import json,csv
from scipy.stats import spearmanr

R=Path('runs')
def read(name):
    with (R/(name+'.csv')).open()as f:return list(csv.DictReader(f))
def values(name):return json.loads((R/(name+'.json')).read_text())
def rank(data,j):
    return int(1+np.sum(data<data[j])) if np.isfinite(data[j]) else None


def check(k,parent=None,colour=None):
    a=read('optics'+str(k)+'_summary')
    b=values('v'+str(k)+'__fine')
    h=np.array([float(r['autocorrelation'])for r in a])
    good=np.array([int(r['considered'])for r in a],dtype=bool)
    assert all(j==int(r['source_row'])for j,r in enumerate(a))
    assert np.all(np.isfinite(h[good]))
    d=dict(inputs=len(a),finite=sum(int(r['finite'])for r in a),accepted=int(good.sum()),
           confirmations=len(b),passed=sum(r['passes']for r in b))
    print(k,d)
    if parent:
        base=read('abs_'+parent+'_screen')
        assert len(a)==len(base)
        v=np.array([float(r['pupil128'])for r in base])
        kept=np.array([bool(int(r['ranked'])) for r in base])
        overlap=good&np.isfinite(v)
        best=np.flatnonzero(good)[h[good].argmin()]
        d.update(parent=parent,original_ranked=int(kept.sum()),both_finite=int(overlap.sum()),
          primary_choice=int(best),primary_old_rank=rank(v,best),primary_in_old_set=bool(kept[best]),
          spearman_between_screens=float(spearmanr(h[overlap],v[overlap]).statistic))
        print(parent,d['primary_choice'],d['primary_old_rank'],d['primary_in_old_set'],d['spearman_between_screens'])
        if colour:
            old=values(colour+'_pair_fits')
            # The additional s-prefixed fits use another initialization of
            # the same glass combination. Count each material set once.
            complete={r['index']%len(v):r['score']for r in old if r['passes'] and not str(r['input']).startswith('s')}
            ix=np.array(list(complete))
            val=np.array(list(complete.values()))
            d.update(archived_rows=ix.tolist(),archived_scores=val.tolist(),
                old_vs_refined=float(spearmanr(v[ix],val).statistic),
                new_vs_refined=float(spearmanr(h[ix],val).statistic),
                old_selection=int(ix[v[ix].argmin()]),new_selection=int(ix[h[ix].argmin()]),
                best_after_fit=int(ix[val.argmin()]))
            print('old/new independent',d['old_vs_refined'],d['new_vs_refined'],d['old_selection'],d['new_selection'],d['best_after_fit'])
    for r in b:
        assert r['source']=='optics'+str(k)
        if r['passes']:
            j=r['source_row']
            assert r['coarse']==h[j]
            check=values('auto_'+r['model']+'_256')
            assert abs(check['score'][0]-r['score'])<1.e-10
    champ=min((r for r in b if r['passes']),key=lambda r:r['score'])
    d.update(best_tested=champ['model'],best_tested_score=champ['score'])
    return d


if __name__=='__main__':
    cases=[(1,'ctt','grey'),(2,'ct2','clear'),(3,'cf9'),(4,),(5,),(6,),(7,)]
    out={str(k):check(k,*args)for k,*args in cases if (R/('v'+str(k)+'__fine.json')).is_file()}
    (R/'sector_comparison.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
