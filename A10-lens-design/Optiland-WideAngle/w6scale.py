"""Physical scale sensitivity and finite continuation in specification space.
Keep one real catalogue, one shared spherical stop and a common image. GPUQ.
"""
import argparse,time
from pathlib import Path
from w6gpu import cp,get,ident,getstate,save,unpack,upload,flat,NV,NC,NZ,pulse,QKEYS
from w6opt import Solver
from w6guide import dumpq
def adapt(s):
    # Default source uses two redundant sampling weights, absent with
    # physical aiming on the one fixed surface. Store f and f-number here.
    targets={
        'constexpr double ef=23.52001,fn=3.800002;':'',
        'DEV void chart(Lens& L,const double*z){':'''DEV void chart(Lens& L,const double*z){
            double ef=L.a[33]>20.?L.a[33]:23.52001;
            double fn=L.a[34]>3.?L.a[34]:3.800002;''',
        'L.a[33]=.5;L.a[34]=1.;':'L.a[33]=ef;L.a[34]=fn;',
        'r.y/(ef*tan(':'r.y/(L.a[33]*tan('}
    for needle,repl in targets.items():
        if s.count(needle)!=1:raise ValueError(needle)
        s=s.replace(needle,repl)
    return s
def envelope(eng,ref,h):
    # The finite probes can be outside the allowed f interval and TTL.
    # They are used solely in the local envelope derivative test.
    _,c,q,J,G,H,fail=eng.stencil(ref)
    d=cp.empty((1,2,NZ+NC+8))
    lm=cp.full(1,1.e-8)
    eng.K('solve',(1,2),128,H,G,c,fail,lm,d)
    x=cp.empty((8,NV))
    eng.K('scaleprobes6',(1,),8,ref,x,h)
    _,C,Q=eng.evaluate(x)
    prices=cp.empty((4,12))
    eng.K('prices6',(1,),4,C,Q,d,h,prices)
    pulse(force=True)
    return dict(per_unit='mm EFL, f-number, mm EFL, f-number at half step',
          fields='total_free amplitude_free constraints profile ttl thickness bfd cap air distortion bad stationarity'.split(),
          prices=prices.get().tolist(),directions=d.get().tolist(),
          anchor=dict(zip(QKEYS,get(q[0]))),failures=fail.get().tolist())
def walk(eng,ref,spec,a,src,keep):
    b=len(spec)
    dest=upload(flat(spec)).reshape(b,2)
    s=cp.broadcast_to(ref,(b,NV)).copy()
    his=[]
    for j in range(1,a.stages+1):
        eng.K('grow6',(b,),1,s,ref,dest,j,a.stages)
        _,c,q=eng.evaluate(s)
        entry=dict(start=dumpq(q))
        best,bq,log=eng.epoch(s,a.steps,.75,1.e-7,1.e-11)
        _,_,v=eng.evaluate(s)
        entry.update(end=dumpq(v),last=log[-1].get().tolist())
        his.append(entry)
        print('profile',j,[(y['proxy'],y['slack']) for y in entry['end']],flush=True)
        keep['trajectory']=his
        save(a.out,keep)
    best,bq,log=eng.epoch(s,a.polish,.40,1.e-8,1.e-13)
    verify=cp.empty((b,5))
    eng.K('scalecheck6',(b,),1,best,verify)
    r=eng.report(s,best,bq,log)
    r.update(spec=spec,actual=verify.get().tolist())
    print('optima',[(t['feasible_quality']['proxy'],t['feasible_quality']['slack']) for t in r['rows']],flush=True)
    if r['winner']!=-1:
        i=r['winner']
        winner=r['rows'][i]
        path=Path(a.out).with_suffix('.best.json')
        save(path,dict(winner['best'],glass=src['glass'],quality=winner['feasible_quality'],
             source=a.out,stop_surface=5,physical_stop=True))
        print('best',path,spec[i],winner['feasible_quality'],flush=True)
    return r
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    start=time.monotonic()
    doc=dict(params=vars(a),hardware=ident(),official=False)
    print('W6 EFL',doc,flush=True)
    targets=[[23.52001,3.800002],[23.54001,3.800002],[23.65001,3.800002],
             [24.,3.800002],[24.47999,3.800002],[23.52001,3.804],[23.52001,3.825],
             [24.47999,3.825]]
    eng=Solver(extra=('w6scale.cuh',),adapt=adapt,order=tuple(a.order),rim=a.rim)
    src=getstate(a.source)
    ref,_=eng.init([src])
    if a.warm:
        eng.epoch(ref,a.warm,.32,1.e-8,1.e-13)
    doc['envelope']=envelope(eng,ref,a.h)
    print('slope',doc['envelope']['prices'],flush=True)
    save(a.out,doc)
    if not a.probe:doc['profile']=walk(eng,ref,targets,a,src,doc)
    doc.update(elapsed_s=time.monotonic()-start)
    save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--order',type=int,nargs=4,default=[7,9,6,8])
    p.add_argument('--rim',type=int,default=16)
    p.add_argument('--warm',type=int,default=6)
    p.add_argument('--stages',type=int,default=4)
    p.add_argument('--steps',type=int,default=4)
    p.add_argument('--polish',type=int,default=22)
    p.add_argument('--h',type=float,default=2.e-5)
    p.add_argument('--probe',action='store_true')
    p.add_argument('--out',required=True)
    main(p.parse_args())
