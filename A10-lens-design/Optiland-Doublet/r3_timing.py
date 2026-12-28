"""Analyze the predeclared active and charged time budgets. Selector sees
only ray-traced internal RMS. Qualification is a post-hoc external audit."""
import sys,json
import numpy as np
from pathlib import Path


def table(rows):
    return {(q['anchor'],q['method'],q['steps']):q for q in rows}


def load(tag):
    return json.loads(Path('runs/'+tag+'.json').read_text())


def run(tag='r3deadline',ref='r3xfer6'):
    src=load(tag)
    targets=table(load(ref+'_official'))
    data=table(load(tag+'_official'))
    assert all(v['ok'] for v in data.values())
    labels=list(dict.fromkeys(k[1]for k in data))
    anchors=src['anchors']
    groups={}
    for key in anchors:
        groups[key]=min(src['baseline'][key],*(v['score']for (k,m,j),v in targets.items() if j==24 and k==key))
    records=[];summaries=[];rep=src['repetitions']
    for typ in ('active','charged'):
        for limit in src[typ+'_limits']:
            temp={}
            for method in labels:
                times=[];raw=[];paired={}
                for sample in src['samples']:
                    key=sample['key'];j=sample['rep']
                    if sample['method']!=method:continue
                    t=np.array(sample[typ+'_ms'])
                    assert (np.diff(t)>0.).all()
                    use=int((t<=limit).sum())
                    orig=src['baseline'][key]
                    merit=orig;best=20.*np.sqrt(merit);winner=-1
                    for k in range(use):
                        r=data[key,method,k]
                        slot,pred=sample['choice'][k]
                        assert slot+1==r['slot']
                        if r['gpu_rms']<best:
                            merit=r['score'];best=r['gpu_rms'];winner=k
                        assert abs(best-pred)<1.e-8
                    ratio=merit/groups[key]-1.
                    item=dict(key=key,rep=j,method=method,completed_step=use-1,
                         chosen=winner,score=merit,relgap=ratio,near=bool(ratio<.00002),
                         hit=bool(merit<=.00430065))
                    paired[key,j]=item
                    raw.append(item)
                assert len(paired)==rep*len(anchors)
                temp[method]=paired
                n=len(raw)
                by_key=[]
                for a in anchors:
                    v=[q for q in raw if q['key']==a]
                    by_key.append(dict(key=a,median=np.median([q['score']for q in v]),
                         near=sum(z['near']for z in v),hit=sum(z['hit']for z in v),
                         fallback=sum(z['chosen']<0 for z in v)))
                out=dict(time=typ,limit=limit,method=method,n=n,
                     near=sum(r['near']for r in raw),hit=sum(r['hit']for r in raw),
                     median_steps=np.median([q['completed_step']for q in raw]),
                     no_result=sum(q['completed_step']<0 for q in raw),
                     mean_excess=np.mean([q['relgap']for q in raw]),per_key=by_key)
                if method!=labels[0]:
                    changes=[v['score']/temp[labels[0]][k]['score']-1. for k,v in paired.items()]
                    out.update(better=sum(s<-.00002 for s in changes),
                        worse=sum(s>.00002 for s in changes))
                summaries.append(out)
                records.append(dict(time=typ,limit=limit,method=method,selected=raw))
                print(typ,limit,method,out['near'],out['hit'],out['median_steps'],
                      out['no_result'],out.get('better'),out.get('worse'))
    report=dict(tag=tag,reference=groups,repetitions=rep,labels=labels,
            anchors=anchors,summary=summaries,raw=records)
    Path('runs/'+tag+'_analysis.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

