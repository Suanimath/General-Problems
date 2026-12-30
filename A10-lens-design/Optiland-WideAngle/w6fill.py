"""Use a temporary index-matched E3 extension to split the E3/E4 group.
All non-air states are virtual. The matched control keeps air at every step.
"""
from pathlib import Path
import time,argparse
from w6gpu import save,cp,ident,getstate,pulse,get,NV
from w6opt import Solver
from w6guide import probe,dumpq
NFILL=10
def adapt(src):
    def sub(a,b):
        nonlocal src
        if src.count(a)!=1:raise ValueError('CUDA layout has changed at '+a)
        src=src.replace(a,b)
    sub('struct Lens {','__device__ double fillIndex6=1.;\nstruct Lens {')
    sub('double m=k%2==0?L.n[3*(k>>1)+1]:1.;',
        'double m=k==5?1.+fillIndex6*(L.n[7]-1.):k%2==0?L.n[3*(k>>1)+1]:1.;')
    sub('m=(p&1)?1.:L.n[3*(p>>1)+w];',
        'm=p==5?1.+fillIndex6*(L.n[6+w]-1.):(p&1)?1.:L.n[3*(p>>1)+w];')
    sub('if(p&1)atten+=L.al[3*((p-1)>>1)+w]*t;',
        '''if(p&1)atten+=L.al[3*((p-1)>>1)+w]*t;
      if(p==6)atten+=fillIndex6*L.al[6+w]*t;''')
    sub('if(h)h[p]=x*x+y*y;',
        'if(h){h[p]=x*x+y*y;if(p==5)h[16]=fmax(0.,1.-ct*ct);}')
    sub('double h[16], walk, dist[ND];','double h[16], walk, dist[ND], critical;')
    sub('(18+ND)*sizeof(double)','(19+ND)*sizeof(double)')
    sub('double h[16]={},walk=1.e4;','double h[17]={},walk=1.e4;')
    sub('double wm=maxwarp(','''if(j<12){
    double a=maxwarp(task&&good?h[16]:0.);
    if((t&31)==0)maxpos(&env.critical,a);
  }
  double wm=maxwarp(''')
    sub('c[k++]=1024.-env.walk-.00010;',
        'c[k++]=fmin(1024.-env.walk-.00010,.996-env.critical);')
    return src

def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not 1<=a.picks<=6 or a.stages<2:raise ValueError(a)
    src=[getstate(x) for x in a.source]
    if any(x.get('air34') or x.get('stop_surface',5)!=5 or
           None in x['glass'] for x in src):raise ValueError('Expect bonded actual materials')
    doc=dict(params=vars(a),device=ident(),official=False,runs=[],
          predictor_fields='temporary_fraction index_d c5 c6 gap power_error'.split())
    print('air insertion',doc,flush=True)
    t=time.monotonic()
    eng=Solver(guide=True,air=True,extra=('w6fill.cuh',),adapt=adapt,env_size=52)
    eng.K('fillset',(1,),1,0,a.stages)
    base,_=eng.init(src)
    b=len(src)*a.picks
    seed=cp.empty((b,NV))
    eng.K('fillstart',(b,),1,base,seed,a.picks)
    tmp=cp.empty((b*NFILL,NV))
    diag=cp.empty((b,NFILL,6))
    pick=cp.empty(b,cp.int32)
    for direct in a.direct:
        arm=dict(direct_to_air=bool(direct),path=[])
        doc['runs'].append(arm)
        s=seed.copy()
        for j in range(1,a.stages+1):
            eng.K('fillset',(1,),1,a.stages if direct else j,a.stages)
            eng.K('setguide',(1,),1,a.guide)
            eng.K('fillstep',(b,),32,s,j,a.stages,direct,tmp,diag)
            _,con,y=eng.evaluate(tmp)
            eng.K('fillsel',(b,),1,tmp,y,con,s,pick)
            # Keep full precision geometric states. Interim mixtures
            # are never exported and do not participate in ranking.
            best,bq,log=eng.epoch(s,a.steps,a.limit,4.e-7,1.e-10)
            q,_=probe(eng,s,0)
            k=pick.get().tolist()
            item=dict(step=j,real=bool(direct or j==a.stages),picks=k,
                proposal=[get(diag[i,r]) if r>=0 else None for i,r in enumerate(k)],
                complex=dumpq(q),last=[get(h) for h in log[-1]])
            arm['path'].append(item)
            doc['wall_s']=time.monotonic()-t
            print('split',direct,j,k,[(h['proxy'],h['slack'],h['bad']) for h in item['complex']],flush=True)
            save(a.out,doc)
        eng.K('fillset',(1,),1,a.stages,a.stages)
        eng.K('setguide',(1,),1,0)
        best,bq,log=eng.epoch(s,a.polish,.35,6.e-8,1.e-13)
        report=eng.report(s,best,bq,log)
        arm.update(report)
        win=report['winner']
        if win!=-1:
            item=report['rows'][win];key=win//a.picks
            dest=Path(a.out).with_suffix('.'+('direct' if direct else 'ramp')+'.json')
            save(dest,dict(item['best'],source=a.source[key],glass=src[key]['glass'],
                           air34=True,stop_surface=6,physical_stop=True,quality=item['feasible_quality']))
            print('real',dest,item['feasible_quality'],flush=True)
        doc['wall_s']=time.monotonic()-t
        save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['KWp3'])
    p.add_argument('--out',required=True)
    p.add_argument('--picks',type=int,default=3)
    p.add_argument('--stages',type=int,default=12)
    p.add_argument('--steps',type=int,default=3)
    p.add_argument('--polish',type=int,default=22)
    p.add_argument('--limit',type=float,default=.7)
    p.add_argument('--guide',type=int,choices=(0,1,2),default=2)
    p.add_argument('--direct',type=int,choices=(0,1),nargs='+',default=[1,0])
    main(p.parse_args())
