"""Keep a chosen fraction of extra radial absorption moment, then release
all comparisons to the same polychromatic OTF. Real glasses only, FP64.
"""
from pathlib import Path
import argparse,time
from w6gpu import cp,getstate,save,ident,pulse,get,unpack
from w6opt import Solver
from w6chord import Chord
from w6slope import summaries
def crease(code):
    if code.count('L.a[33]=.5;')!=1:raise RuntimeError('missing launch slot')
    code=code.replace('L.a[33]=.5;','')
    before=r'''
// Slot 33 has no optical effect outside W6_BLEND.
#ifdef W6_BLEND
#error Incompatible with stop homotopy
#endif
DEV double secondRadial(const Lens&v){
  const double a=ef/(2.*fn);
  double u=a,t=0.,n=1.;
  for(int i=0;i<5;i++){
     double r=(i&1)?1.:v.n[3*(i/2)+1];
     t-=(r-n)*v.a[i]*u;
     u+=t*v.a[16+i]/r;
     n=r;
  }
  double s=t/v.n[7],Z=v.a[20],W=v.a[16],q=-(1.-1./v.n[1])*v.a[0]*a;
  double H3=v.a[6]*u*u-v.a[4]*sq(u-Z*s)+Z*s*s;
  double H1=v.a[1]*sq(a+W*q)-v.a[0]*a*a+W*q*q;
  return H1+H3;
}
KERNEL void tintSet(Lens*L,const Lens*ref,double ratio,double floor,double*record){
   int b=blockIdx.x;
   double H=secondRadial(L[b]),base=secondRadial(*ref);
   double start=record[4*b];
   if(ratio>=0.){
       start=H;
       record[4*b]=H;
       L[b].a[33]=(b&1)?base+fmax(floor*base,ratio*(H-base)):0.;
       record[4*b+1]=L[b].a[33];
   }else{
       record[4*b+2]=H;
       record[4*b+3]=(b&1)?H-L[b].a[33]:H-start;
       L[b].a[33]=.5;
   }
}
'''
    code=code.replace('KERNEL void geom',before+'\nKERNEL void geom')
    line='  double slack=1.e4;'
    if code.count(line)!=1:raise ValueError('slack')
    return code.replace(line,'''  if(a[33]>1.)c[1]=fmin(c[1],.20*(secondRadial(Ls[b])-a[33]));
'''+line)
def all_depth(code):
    code=crease(code)
    i=code.index('DEV double secondRadial(')
    j=code.index('KERNEL void tintSet',i)
    return code[:i]+Path('w6bilateral.cuh').read_text().split('KERNEL void bilateral')[0]+r'''
DEV double secondRadial(const Lens&v){
    BWray d; d.run(v,0,1);
    double s=0.;
    for(int j=0;j<8;j++)s+=d.gram(v,d,j)*v.al[3*j+1];
    return s/v.al[1];
}
'''+code[j:]
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    t=time.monotonic()
    source=getstate(a.source)
    sets=[r for r in source['scan'] if r['family'] in a.groups]
    starts=[]
    for r in sets:
        if None in r['glass'] or any(r['glass'][j]!='MISC:Rubin-grey' for j in (0,2)):raise ValueError('physical lenses')
        for arm in a.select:
            if r['selection'][arm]>=0:starts.append((r['family']+'-'+str(arm),r['glass'],r['seeds'][arm]))
    if not starts:raise ValueError('no starts')
    doc=dict(official=False,params=vars(a),device=ident(),arms=['free','hold and release'],
             absorption='initial minimum_if_held measured_before_release last_minus_min_or_change',runs=[])
    c=Chord(adapt=all_depth if a.all_depth else crease)
    f=Solver()
    ref,_=c.init([getstate(source['params']['source'])])
    for off in range(0,len(starts),a.batch):
        items=starts[off:off+a.batch]
        s=cp.repeat(cp.asarray([v[2] for v in items],cp.float64),2,0)
        b=len(s)
        cur=dict(tags=[i[0] for i in items],offset=off)
        mat=cp.zeros((b,4))
        c.K('tintSet',(b,),1,s,ref,a.ratio,a.floor,mat)
        print('taper',cur['tags'],flush=True)
        c.mode(1)
        _,_,h1=c.epoch(s,a.begin,.62,2.e-6,1.e-11)
        c.mode(0)
        _,_,h2=c.epoch(s,a.stay,.43,1.e-7,1.e-12)
        c.K('tintSet',(b,),1,s,ref,-1.,0.,mat)
        _,_,q=f.evaluate(s)
        pulse()
        cur.update(absorption=mat.get().tolist(),endpoints=[unpack(get(x)) for x in s],
               after_begin=h1[-1].get().tolist(),after_stay=h2[-1].get().tolist(),before_release=summaries(q))
        print('release',[(r['proxy'],r['slack']) for r in cur['before_release']],flush=True)
        best,bq,h=f.epoch(s,a.polish,.48,1.e-7,1.e-13)
        cur.update(f.report(s,best,bq,h))
        for i,x in enumerate(cur['rows']):x['glass']=items[i//2][1]
        j=cur['winner']
        if j>=0:
            x=cur['rows'][j]
            save(Path(a.out).with_suffix('.c'+str(off)+'.json'),dict(x['best'],glass=x['glass'],
                  quality=x['feasible_quality'],source=a.out,stop_surface=5,physical_stop=True))
        doc['wall_s']=time.monotonic()-t
        doc['runs'].append(cur)
        save(a.out,doc)
        print('best',j,[x['feasible_quality']['proxy'] for x in cur['rows']],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True)
    p.add_argument('--groups',nargs='+',required=True)
    p.add_argument('--select',type=int,nargs='+',default=[0])
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--ratio',type=float,default=.6)
    p.add_argument('--floor',type=float,default=.004)
    p.add_argument('--begin',type=int,default=16)
    p.add_argument('--stay',type=int,default=21)
    p.add_argument('--all-depth',action='store_true')
    p.add_argument('--polish',type=int,default=25)
    p.add_argument('--out',required=True)
    main(p.parse_args())
