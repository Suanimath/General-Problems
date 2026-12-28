"""Compare matched, unrefocused perturbations without a yield assumption.

The mirrored pairs provide an exact odd/even decomposition in each
direction. The decomposition is a finite-difference diagnostic. No claim
of independent draws or confidence interval is made.
"""
import numpy as np
from pathlib import Path
import json,sys,csv

def describe(v):
    return dict(min=float(np.min(v)),mean=float(np.mean(v)),max=float(np.max(v)),
       quantile90=float(np.quantile(v,.90)),median=float(np.median(v)),quantile99=float(np.quantile(v,.99)))

def compare(summary,dst,key,reference):
    assert all(a.startswith('x4')for a in (summary,dst,key,reference))
    doc=json.load(open('runs/'+summary+'_cudacheck.json'))
    record={q['key']:q for q in doc['records']if q['N']==256}
    assert all(record[a]['samples']==record[a]['passed'] for a in (key,reference))
    with open('runs/'+summary+'_cudacheck.csv')as stream:rows=list(csv.DictReader(stream))
    x={}
    for a in (key,reference):
        g=json.load(open('runs/'+a+'_replicate.json'))
        assert g['sha256']==doc['sha256'][a] and g['seed']==73531
        with open('runs/'+a+'_replicate.csv')as s:geom=list(csv.DictReader(s))
        nominal=record[a]['nominal']['score']
        d={int(q['index']):float(q['score'])for q in rows if q['key']==a and q['N']=='256' and int(q['index'])>=0}
        assert set(d)==set(range(2048)) and all(geom[j]['passes']=='True' for j in d)
        score=np.array([d[j] for j in range(2048)])
        rms=np.array([float(g['max_RMS_um'])for g in geom])
        linear=.5*(score[:1024]-score[1024:])
        even=.5*(score[:1024]+score[1024:])-nominal
        assert max(abs(score[:1024]-(nominal+even+linear)))<1.e-14
        assert max(abs(score[1024:]-(nominal+even-linear)))<1.e-14
        x[a]=dict(nominal=nominal,rms_um=rms,score=score,odd=linear,excess=even)
    metrics={}
    for k in ('score','rms_um','excess','odd'):
        u,v=[x[a][k]for a in (key,reference)]
        if k=='odd':u,v=abs(u),abs(v)
        stat=dict(count=len(u),winner_count=int(np.sum(u<v)),ratio_of_means=float(u.mean()/v.mean()),
          challenger=describe(u),reference=describe(v),difference=describe(u-v),
          minimum_difference_index=int(np.argmin(u-v)),maximum_difference_index=int(np.argmax(u-v)))
        metrics[k]=stat
        print(k,stat['winner_count'],stat['count'],stat['ratio_of_means'],stat['difference']['mean'],flush=True)
    target=Path('runs/'+dst+'_paired.json')
    results=dict(key=key,reference=reference,source=summary,geometry_tolerance='31D, paired non-random comparison under frozen seed 73531',
        method='For each 1024 mirrored pair, excess is mean loss minus nominal. Odd is absolute half-difference.',
        nominal=[x[a]['nominal']for a in (key,reference)],metrics=metrics)
    target.write_text(json.dumps(results,indent=1)+'\n')
    with open('runs/'+dst+'_paired.csv','w',newline='')as s:
        out=csv.writer(s)
        out.writerow(['index',key+'_loss',reference+'_loss','loss_difference',key+'_RMS_um',reference+'_RMS_um'])
        for j in range(2048):
            u,v=[x[a]['score'][j]for a in (key,reference)]
            out.writerow([j,u,v,u-v,x[key]['rms_um'][j],x[reference]['rms_um'][j]])
if __name__=='__main__':compare(*sys.argv[1:])

