"""Physical stop exchange via normalized pupil transport. CUDA only.
Intermediate values of the path parameter never define a submission.
"""
import argparse
import time
from pathlib import Path
from w6gpu import getstate, cp, pulse, ident, get, QKEYS, NZ, save, unpack, read
from w6opt import Solver, HISTORY

# CUDA surface slots 5 and 6 coincide. The second column is the actual
# index in the sequence of fifteen physical refracting surfaces.
SURFACES={0:0,1:1,2:2,3:3,4:4,6:5,7:6,8:7,9:8,10:9,11:10,12:11,13:12,14:13,15:14}

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['KWp3','KTp2','s4ash'])
    p.add_argument('--sides',nargs='+',type=int,choices=tuple(SURFACES),default=[6,4,7,8])
    p.add_argument('--stages',type=int,default=6)
    p.add_argument('--steps',type=int,default=6)
    p.add_argument('--polish',type=int,default=22)
    p.add_argument('--limit',type=float,default=.42)
    p.add_argument('--out',required=True)
    p.add_argument('--survey',action='store_true')
    a=p.parse_args()
    data=dict(config=vars(a),device=ident(),path=[],history_keys=HISTORY)
    print('W6 moving physical aperture',data,flush=True)
    t0=time.monotonic()
    engine=Solver(move=True,extra=('w6motion.cuh',))
    src=[getstate(k) for k in a.source]
    if any(not x.get('glass') or None in x['glass'] for x in src):
        raise ValueError('Use a completely real glass prescription')
    b=len(src)
    engine.K('aimstage',(1,),1,6,0,1)
    base,_=engine.init(src)
    for side in a.sides:
        s=base.copy()
        z=cp.empty((b,NZ))
        group=dict(target_slot=side,stop_surface=SURFACES[side],stages=[])
        data['path'].append(group)
        for j in range(a.stages+1):
            engine.K('aimstage',(1,),1,side,j,a.stages)
            fresh=cp.empty_like(s)
            engine.K('init0',(b,),1,s,fresh,z)
            s=fresh
            r,c,q=engine.evaluate(s)
            pulse()
            row=dict(j=j,physical_stop=j in (0,a.stages) or side==6,unoptimized=[dict(zip(QKEYS,get(y))) for y in q])
            if not a.survey and j:
                best,bestq,log=engine.epoch(s,a.steps,a.limit,7.e-7,3.e-10)
                row.update(last_history=[get(v) for v in log[-1]],
                           best=[dict(zip(QKEYS,get(v))) for v in bestq])
            group['stages'].append(row)
            data['wall_s']=time.monotonic()-t0
            save(a.out,data)
            print('stage',side,j,[(d['proxy'],d['slack'],d['bad']) for d in row['unoptimized']],flush=True)
        if a.survey:continue
        # Only a legal surface can enter this endpoint selection.
        engine.K('prefer',(b,),1,s,best,bestq)
        best,bestq,log=engine.epoch(s,a.polish,.35,1.e-7,1.e-13)
        summary=engine.report(s,best,bestq,log)
        group['physical']=summary
        w=summary['winner']
        if w!=-1:
            lead=summary['rows'][w]
            pth=Path(a.out).with_suffix('.surface'+str(SURFACES[side])+'.json')
            save(pth,dict(lead['best'],glass=src[w]['glass'],stop_surface=SURFACES[side],physical_stop=True,
                          quality=lead['feasible_quality'],source=a.source[w]))
            print('physical',side,pth,lead['feasible_quality'],flush=True)
        data['wall_s']=time.monotonic()-t0
        save(a.out,data)

if __name__=='__main__':main()
