"""Independent geometry improvement at successively finer overlap grids.
Records the *original* W6 pupil target and re-reads the physical prescription.
No change of catalogue, rated field angles, wavelength, f-number or hard limits.
"""
import argparse
from pathlib import Path
import json
import time
from w6gpu import cp,ident,pulse,get,getstate,save,QKEYS
from w6opt import Solver
from w6audit import Engine

def report(x):
    return dict(zip(QKEYS,get(x)))

def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    data=dict(params=vars(a),device=ident(),steps=[],official=False)
    start=time.monotonic()
    src=getstate(a.source)
    if 'glass' not in src or None in src['glass']:raise ValueError('Real material list required')
    air=src.get('air34',False)
    stop=src.get('stop_surface',6 if air else 5)
    if stop!=(6 if air else 5):raise ValueError('This script holds the E4-front stop')
    state=src
    grid=[((7,9,6,8),16),((10,12,8,10),32),((12,14,10,12),64)]
    print('W6 matched high-order grid',data,flush=True)
    for order,rim in grid[a.lo:a.hi]:
        eng=Solver(order,rim,air=air)
        x,_=eng.init([state])
        r,c,q=eng.evaluate(x)
        err=cp.empty((1,2))
        eng.K('rescheck',(1,),256,r,q,err)
        pulse()
        row=dict(order=order,rim=rim,initial=report(q[0]),identity=get(err[0]))
        print('initial',order,row,flush=True)
        best,bq,log=eng.epoch(x,a.steps,a.limit,a.eta,1.e-14)
        summary=eng.report(x,best,bq,log)
        row.update(summary)
        item=summary['rows'][0]
        name=Path(a.out).with_suffix('.q'+str(order[0])+'.json')
        if summary['winner']!=-1:
            state=dict(item['best'],air34=air,stop_surface=stop,physical_stop=True,
                   source=a.source,glass=src['glass'],quality=item['feasible_quality'])
            save(name,state)
            row['candidate']=str(name)
        row['wall_s']=time.monotonic()-start
        data['steps'].append(row)
        print('polish',item['quality']['proxy'],item['quality']['slack'],
              item['feasible_quality']['proxy'],flush=True)
        save(a.out,data)
        del r,c,q,x,err,best,bq,log,eng
        cp.get_default_memory_pool().free_all_blocks()
    if not a.audit:return
    engine=Engine(fft_check=a.fft)
    for row in data['steps']:
        if not row.get('candidate'):continue
        name=Path(row['candidate'])
        payload=getstate(str(name))
        raw=engine.make_lens(payload,name.stem)
        audit=engine.audit(json.loads(raw),False,True,['runs/w5_KWp3_check.json'])
        ok=audit['independent_pass_with_fine_distortion']
        if ok:
            cand=name.with_suffix('.optiland.json')
            with cand.open('xb') as f:f.write(raw)
            if cand.read_bytes()!=raw:raise RuntimeError('round-trip mismatch')
            row['optiland']=str(cand)
        else:
            audit=json.loads(json.dumps(audit),parse_constant=lambda _:None)
        row['audit']=audit
        row['audit_wall_s']=time.monotonic()-start
        print('Independent',name,ok,(audit['grid256'] or {}).get('score'),
               (audit['grid512'] or {}).get('score'),audit['distortion'],flush=True)
        save(a.out,data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--out',required=True)
    p.add_argument('--lo',type=int,default=0)
    p.add_argument('--hi',type=int,default=3)
    p.add_argument('--audit',action='store_true')
    p.add_argument('--fft',action='store_true')
    p.add_argument('--steps',type=int,default=16)
    p.add_argument('--limit',type=float,default=.09)
    p.add_argument('--eta',type=float,default=2.e-10)
    main(p.parse_args())
