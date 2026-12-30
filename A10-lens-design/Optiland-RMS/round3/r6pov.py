"""Physical stop on either face or on a plane of a selected gap. FP64 CUDA.
Fixed plane fractions allow a common 23-DOF Jacobian across all cases.
No new glass or optically powered surface is introduced.
"""
import argparse,time
from pathlib import Path
from r6height import FLAGS
import r6lag as L
from r6gpu_search import Batch,catalog,empty,down,kernel,launch,check,read,budget,exported,module
from o6host import cp,pulse,ident
SET=r'''
__device__ int plane6=-1;
__device__ double pos6=0.;
extern "C" __global__ void stop6(long long i,double r){plane6=i;pos6=r;}
'''
def once(code,x,y):
    if code.count(x)!=1:raise ValueError(x)
    return code.replace(x,y)
def build():
    rays=Path('r6gpu_rays.cu').read_text()
    rays=once(rays,'int face=mode>=6?', 'if(plane6>=0)mode=(plane6+1)/2; int face=mode>=6?')
    geom=Path('r6gpu_opt.cu').read_text()
    geom=once(geom,'C-=p*A;D0-=p*B;',r'''C-=p*A;D0-=p*B;
  if(i==plane6){
    double g=z[12+i]*pos6;
    ast=A+g*C;bst=B+g*D0;
    ad=A1+g*C1+(k==12+i?3.*pos6*C:0.);
  }''')
    geom=once(geom,'s[43]=k?0.:.5;', 's[43]=k?0.:(plane6>=0?pos6:.5);')
    geom=once(geom,'f[42+i]=i==stop?', 'f[42+i]=plane6<0&&i==stop?')
    # Add the vertices and rim of the plane to the stronger independent
    # audit. The proxy may temporarily allow the plane to cross a cap.
    audit=Path('r6gpu_audit.cu').read_text()
    audit=once(audit,'C-=A*p;D0-=B*p;t+=s[12+i];',r'''C-=A*p;D0-=B*p;t+=s[12+i];
  if(i==plane6){s[55]=A+pos6*s[12+i]*C;s[56]=B+pos6*s[12+i]*D0;}''')
    audit=once(audit,'if(partial&&i==sw)', 'if(partial&&i==sw&&plane6<0)')
    audit=once(audit,'n0=n1;pt.z-=s[i+12];',r'''
  if(plane6==i){
     double dt=(pos6*s[12+i]-pt.z)/ray.z;
     if(partial){dst=pt+ray*dt;return true;}
     mind=fmin(mind,dt);
     pt=pt+ray*dt;
  }
  n0=n1;pt.z-=s[i+12];''')
    audit=once(audit,'out[0]=mse/(15.*.025*.025);',r'''
 if(plane6>=0){
    double z=pos6*s[12+plane6];
    for(int i=0;i<plane6;i++)z+=s[12+i];
    double h=0.;
    for(int i=0;i<12;i++){
       double r=fmin(s[54],fmax(s[42+i],s[42+(i^1)]));
       double e=sag(s[i],r);
       double q=i<=plane6?z-h-fmax(0.,e):h-z+fmin(0.,e);
       sep=fmin(sep,q);
       h+=s[12+i];
    }
 }
 out[0]=mse/(15.*.025*.025);''')
    return (cp.RawModule(code='#define R6_METER 1\n'+SET+rays+'\n'+geom,options=FLAGS),
            cp.RawModule(code=SET+audit,options=FLAGS))
def main(a):
    t=time.monotonic()
    if Path(a.out).exists():raise FileExistsError(a.out)
    mod,audit=build()
    source='models/f4n5.report.json'
    ref=read(source)
    s,stop=exported(ref,audit)
    g,pick,near,cat=catalog(mod)
    doc=dict(source=source,device=ident(),official=False,catalog=cat,params=vars(a),results=[])
    start=empty(2*a.pairs,64)
    launch(mod,'seed',len(start),(s,g,pick,near,len(start),0,a.seed,start,stop,0.))
    pulse(force=True)
    print('R6 physical aperture',doc['device'],vars(a),flush=True)
    cases=([(a.gap,-1,0.),(a.gap+1,-1,0.)] if not a.planes_only else [])
    cases.extend((a.gap,a.gap,f) for f in a.fractions)
    for sw,plane,frac in cases:
        tick=time.monotonic()
        for mod0 in (mod,audit):
            launch(mod0,'stop6',1,(plane,frac),1)
        z=start.copy()
        b=Batch(mod,sw,len(z),(4,8,24),3.e3,2.e-6)
        cy=dict(after=sw,plane=plane,fraction=frac)
        if a.check:cy['derivative']=b.finite_difference(z)
        _,v=b.optimize(z,a.steps,3,1.25)
        best,stats=b.shortlist(z,v,a.keep)
        cy.update(coarse=stats,coarse_budget=budget(mod))
        fine=Batch(mod,sw,len(best),(7,14,48),2.e5,5.e-7)
        _,w=fine.optimize(best,a.polish,3,.55)
        final,stats=fine.shortlist(best,w,a.audit)
        full=Batch(mod,sw,len(final),(12,24,128),1.e6,2.e-7)
        lens,val=full.physical(final)
        cy.update(fine=stats,final=down(final),lens=down(lens),values=down(val),
                  fine_budget=budget(mod),audit=[])
        for j,f in enumerate(lens):
            launch(audit,'setup',1,(f,f,0.,sw,f,1),1)
            tests=[]
            for gr in ((16,64,0.,256,.999999,15),(32,128,.351,1440,1.,15)):
                tests.append(check(audit,f,sw,ref['score'],*gr))
            cy['audit'].append(tests)
        cy['wall_s']=time.monotonic()-tick
        print('pupil',sw,plane,frac,[(x[0]['score'],x[1]['score'],x[1]['cuda_checks_passed'],
                                     x[1]['minimum_separation_mm']) for x in cy['audit']],flush=True)
        doc['results'].append(cy)
        doc['wall_s']=time.monotonic()-t
        L.save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--fractions',type=float,nargs='+',default=[.0001,.5,.9999])
    p.add_argument('--planes-only',action='store_true')
    p.add_argument('--gap',type=int,choices=[1,3,5,7,9],default=5)
    p.add_argument('--seed',type=int,default=3279)
    p.add_argument('--pairs',type=int,default=8)
    p.add_argument('--keep',type=int,default=3)
    p.add_argument('--audit',type=int,default=1)
    p.add_argument('--steps',type=int,default=22)
    p.add_argument('--polish',type=int,default=37)
    p.add_argument('--check',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not all(0.<=f<=1. for f in a.fractions):raise ValueError('fraction')
    main(a)
