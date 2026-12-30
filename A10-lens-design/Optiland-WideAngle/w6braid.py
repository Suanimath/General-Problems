"""From an inverse front relay to a rear catalogue relaxation.
Both paired routes see identical material/geometry passes including
the Frank-Wolfe loop and the final polish. No CPU numerical backend.
"""
import time,argparse
from pathlib import Path
from w6conditional import Conditional
from w6guide import probe,dumpq
from w6gpu import cp,getstate,save,ident,unpack,get
from w6search import SLOTS

def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    t=time.monotonic()
    doc=dict(params=vars(a),device=ident(),official=False,positions=SLOTS,
             rows=['all real fixed', 'front fixed, joint rear relaxation'],runs=[])
    print('Braid',doc,flush=True)
    mod=Conditional()
    inputs=getstate(a.source)['scan']
    labels=mod.labels
    doc['names']=labels
    selected=[row for row in inputs if row['family'] in a.groups]
    if not selected:raise ValueError('no front records')
    for offset in range(0,len(selected),a.batch):
        block=selected[offset:offset+a.batch]
        if any(row['selection'][0]<0 for row in block):raise ValueError('empty front row')
        seeds=[];locks=[];tags=[];notes=[]
        for row in block:
            for arm in (0,1):
                seeds.append(row['seeds'][0])
                locks.append([labels.index(row['glass'][k]) if not arm or k not in a.free else -1 for k in SLOTS])
                tags.append(row['family'])
                notes.append([v if not arm or k not in a.free else None for k,v in enumerate(row['glass'])])
        s=cp.asarray(seeds,cp.float64)
        fixed=cp.asarray(locks,cp.int32)
        raw,_=probe(mod,s,0)
        run=dict(tags=tags,initial=dumpq(raw),locks=locks,stages=[])
        doc['runs'].append(run)
        mod.K('setguide',(1,),1,a.guide)
        mod.epoch(s,a.warm,.50,2.e-6,1.e-10)
        init,_=probe(mod,s,0)
        run['warm']=dumpq(init)
        print('front',tags,[(q['proxy'],q['slack']) for q in run['warm']],flush=True)
        for k in range(a.stages):
            mod.K('setguide',(1,),1,a.guide if k<a.release else 0)
            info=mod.realize(s,fixed,a,a.stages-k)
            _,_,h=mod.epoch(s,a.steps,a.limit,4.e-7,1.e-12)
            qual,_=probe(mod,s,0)
            info.update(quality=dumpq(qual),history=h[-1].get().tolist())
            run['stages'].append(info)
            print('stage',k,info['failed'],[(r['proxy'],r['slack']) for r in info['quality']],flush=True)
        best,bq,h=mod.epoch(s,a.polish,.36,1.e-7,1.e-13)
        run.update(mod.report(s,best,bq,h))
        for j,z in enumerate(run['rows']):
            z['glass']=notes[j]
            code=tags[j]+('v' if j%2 else 'r')
            q=z['quality']
            print('release',code,q['proxy'],q['slack'],z['feasible_quality']['proxy'],flush=True)
            out=Path(a.out).with_suffix('.'+code+'.json')
            if out.exists():raise FileExistsError(out)
            save(out,dict(z['last'],glass=notes[j],material_relaxation=bool(j%2),
                source=a.out,quality=q,stop_surface=5,physical_stop=True))
        doc['wall_s']=time.monotonic()-t
        save(a.out,doc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='runs/w6front2.json')
    p.add_argument('--groups',nargs='+',default=['src1','b1','l1','p1'])
    p.add_argument('--free',nargs=3,type=int,default=[4,5,6],choices=SLOTS)
    p.add_argument('--guide',type=int,choices=(1,2),default=2)
    p.add_argument('--warm',type=int,default=9)
    p.add_argument('--release',type=int,default=2)
    p.add_argument('--stages',type=int,default=7)
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--polish',type=int,default=19)
    p.add_argument('--limit',type=float,default=.48)
    p.add_argument('--radius',type=float,default=.18)
    p.add_argument('--ridge',type=float,default=4.e-7)
    p.add_argument('--price',type=float,default=2.e-7)
    p.add_argument('--fw',type=int,default=128)
    p.add_argument('--active',type=int,choices=(0,1,2),default=1)
    p.add_argument('--extended',action='store_true')
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not(1<=a.batch<=4 and len(set(a.free))==3 and 0<a.radius<=1):raise ValueError(a)
    main(a)

