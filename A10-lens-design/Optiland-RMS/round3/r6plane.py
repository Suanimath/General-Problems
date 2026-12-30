"""Stop replacement with a nonintersecting air stop and three ray colours.
Numerical work, branch selection and audit on CUDA, via gpuq only.
"""
import argparse,time
from pathlib import Path
from o6host import cp,pulse,ident
from r6gpu import upload,check,module,exported
from r6gpu_search import Batch,empty,launch,catalog,read,budget,down
from r6height import FLAGS
import r6lag as L

def switch(s,D):
    for a,b in D.items():
        if s.count(a)!=1:raise RuntimeError((a,s.count(a)))
        s=s.replace(a,b)
    return s

def optimizer():
    src=Path('r6gpu_rays.cu').read_text()+'\n'+Path('r6gpu_opt.cu').read_text()
    # Use z[54] throughout line search as an offset fraction; -1 means
    # keep the original spherical stop. Rays measure the intersection with
    # the stop after refraction on the third element for a plane.
    src=switch(src,{
      'int face=mode>=6?mode-6:-1, gap=mode>=6?-1:2*mode-1;':
      '''bool air=state[64*b+54]>=0.;
         int face=air?-1:5,gap=air?5:-1;''',
      'if(i==sw){ast=A;bst=B;ad=A1;}':
      'if(i==5){ast=A;bst=B;ad=A1;}',
      'A1+=C1*h+C*dh;A+=C*h;B+=D0*h;':
      '''if(i==5&&z[54]>=0.){
          ast+=z[54]*C*h;bst+=z[54]*D0*h;ad+=z[54]*(C1*h+C*dh);
        }
        A1+=C1*h+C*dh;A+=C*h;B+=D0*h;''',
      's[43]=k?0.:.5;':
      '''s[43]=k?0.:z[54];
         if(!k&&s[43]>=0.&&!(s[43]<=1.&&s[5]<=0.&&s[6]>=0.&&s[17]>0.))atomicExch(bad+b,1);''',
      'f[42+i]=i==stop?s[42]':'f[42+i]=(i==stop&&s[43]<0.)?s[42]'})
    return cp.RawModule(code='#define R6_METER 1\n'+src,options=FLAGS)

def verifier():
    # Independent Cartesian ray solver uses a vertex-relative axial
    # distance, not the optimizer's exit-direction extrapolation.
    src=Path('r6gpu_audit.cu').read_text()
    src=switch(src,{
     'double d=s[12+i]/((i%2)?1.:m);':
     '''double d=s[12+i]/((i%2)?1.:m);
        if(i==5&&s[60]>=0.){s[55]+=C*d*s[60];s[56]+=D0*d*s[60];}''',
     'if(partial&&i==sw){dst=pt;return true;}':
     'if(partial&&i==sw&&s[60]<0.){dst=pt;return true;}',
     'n0=n1;pt.z-=s[i+12];':
     '''if(i==5&&s[60]>=0.){
           double step=(s[60]*s[17]-pt.z)/ray.z;
           if(!(step>=0.))return false;
           if(partial){dst=pt+ray*step;return true;}
           mind=fmin(mind,step);
        }
        if(i==6&&s[60]>=0.){
           if(!(pt.z+(1.-s[60])*s[17]>=0.))return false;
           mind=fmin(mind,pt.z+(1.-s[60])*s[17]);
        }
        n0=n1;pt.z-=s[i+12];''',
     'out[0]=mse/(15.*.025*.025);':
     '''if(s[60]>=0.) {
          if(!(s[60]<=1.&&s[17]>0.))sep=-1.;
          for(int i=0;i<12;i++){
             double ri=fmax(s[42+i],s[42+(i^1)]),r=fmin(ri,s[54]),d=0.;
             if(i<=5){
                for(int h=i;h<5;h++)d+=s[12+h];
                sep=fmin(sep,d+s[60]*s[17]-fmax(0.,sag(s[i],r)));
             }else{
                for(int h=6;h<i;h++)d+=s[12+h];
                sep=fmin(sep,d+(1.-s[60])*s[17]+fmin(0.,sag(s[i],r)));
             }
          }
       }
       out[0]=mse/(15.*.025*.025);'''})
    return cp.RawModule(code=src,options=FLAGS)
def audit(z,m,v,stop,score,a):
    S=Batch(m,stop,len(z),(12,24,128),1.e6,2.e-7)
    f,val=S.physical(z)
    data=cp.concatenate((f,z[:,54:55]),axis=1)
    init=data[:,55:59].copy()
    for p in data:launch(v,'setup',1,(p,p,0.,stop,p,1),1)
    delta=cp.max(cp.abs(data[:,55:59]-init),axis=1)
    if not cp.all((delta<1.e-8)|(val[:,3]>0.)).item():
        raise ValueError(('inconsistent d line and pupil',down(delta)))
    print('paraxial',down(delta),flush=True)
    result=[]
    for i,p in enumerate(data):
        probes=[]
        for conf in [(16,64,0.,256,.999999,15),(32,128,.351,1440,1.,15)]:
            item=check(v,p,stop,score,*conf)
            probes.append(item)
        y=probes[-1]
        print('aperture audit',i,y['score'],y['cuda_checks_passed'],y['minimum_separation_mm'],flush=True)
        result.append(probes)
    return dict(lens=down(data),pilot=down(val),comparison=result,paraxial_error=down(delta))
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    t=time.monotonic()
    m=optimizer();v=verifier()
    report=read('models/f4n5.report.json')
    raw,stop=exported(report,module('r6gpu_audit.cu'))
    if stop!=5:raise ValueError(stop)
    g,id0,near,cat=catalog(m)
    anchor=empty(1,64)
    launch(m,'seed',1,(raw,g,id0,near,1,0,347,anchor,stop,0.))
    if cp.any(id0!=anchor[0,42:48]).item():raise ValueError('base glass')
    doc=dict(params=vars(a),device=ident(),official=False,catalog=cat,score=report['score'])
    if a.pool:
        q=upload(read(a.pool)[a.key])
        init=q[a.offset::a.stride][:a.pairs].copy()
        if len(init)!=a.pairs:raise ValueError('missing initial rows')
        idx=init[:,42:48].astype(cp.int32)
        if not cp.all(cp.abs(g[idx].reshape((-1,18))-init[:,24:42])<1.e-10).item():
            raise ValueError('material mapping')
    else:init=cp.repeat(anchor,a.pairs,axis=0)
    z=cp.repeat(init,2,axis=0)
    w=upload(a.frac)
    z[:,48]=a.ridge;z[:,49]=0.;z[:,51]=cp.arange(len(z))%2
    z[:,54]=-1.;z[1::2,54]=w[cp.arange(len(init))%len(w)]
    z[:,56:]=0.
    print('stop candidates',a,down(z[:,54]),flush=True)
    doc.update(initial=down(z))
    if not a.pool:
        pre=Batch(m,stop,1,(7,14,48),1.e3,3.e-6)
        doc.update(gradient_check=[pre.finite_difference(z[j:j+1]) for j in (0,1)])
        print('jacobian',doc['gradient_check'][1]['relative_L2'][:2],flush=True)
        doc.update(unoptimized=audit(z[:4],m,v,stop,report['score'],a))
    L.save(a.out,doc)
    batch=Batch(m,stop,len(z),(6,12,32),2.e4,1.e-6)
    init_eval=batch.evaluate(z)[3]
    _,val=batch.optimize(z,a.steps,3,1.1)
    doc.update(original=down(init_eval),warm=down(val),warm_geometry=down(z),work=budget(m))
    print('rough',down(val[:,1]),flush=True)
    L.save(a.out,doc)
    fine=Batch(m,stop,len(z),(8,16,48),2.e5,3.e-7)
    _,quality=fine.optimize(z,a.fine,3,.37)
    done,stats=fine.shortlist(z,quality,a.audit)
    doc.update(final_geom=down(z),values=down(quality),stats=stats,polished=budget(m),chosen=down(done))
    L.save(a.out,doc)
    doc.update(audit=audit(done,m,v,stop,report['score'],a),extra=budget(m),wall=time.monotonic()-t)
    L.save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--frac',nargs='+',type=float,default=[.001,.15,.35,.65,.85,.999])
    p.add_argument('--pool')
    p.add_argument('--key',default='initial')
    p.add_argument('--ridge',type=float,default=.001)
    for name,n in [('steps',18),('fine',32),('pairs',6),('audit',2),('offset',0),('stride',2)]:
        p.add_argument('--'+name,type=int,default=n)
    a=p.parse_args()
    if not 1<=a.audit<=a.pairs or not all(0.<f<1. for f in a.frac):raise ValueError('aperture position')
    main(a)

