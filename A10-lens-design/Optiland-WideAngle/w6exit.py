"""D-line constrained exit-pupil scan. CUDA FP64 only, no host scoring."""
import time,argparse
from pathlib import Path
from w6gpu import FLAGS,cp,get,ident,pulse,save,getstate,NV
from w6path import PathEngine
from w6search import book
STATS='samples real_roots roots both transfer curvature chart_ok rays traceable retained nondegenerate'.split()
NAMES='finite rim rms_mm cap edge distortion min_bulk U loss_contrast chief_v expansion c14 c15 root petzval_error transfer_error xp sample'.split()
CASES={'normal':(None,None),'f':('HOYA:FCD515',None),'f5':('HOYA:FCD505',None),
       'k':('SUMITA:K-GFK70',None),'z':(None,'CDGM:H-ZF88GT'),'p':(None,'SCHOTT:P-SF68'),
       's':(None,'SUMITA:K-PSFn215'),'v':('SUMITA:K-LaFK58',None),
       'kb':('SUMITA:K-GFK70','OHARA:L-BBH1'),'fb':('HOYA:FCD515','OHARA:L-BBH1')}
def module():
    code=Path('w6ray.cuh').read_text()
    line='if(h)h[p]=x*x+y*y;'
    if code.count(line)!=1:raise ValueError('Trace code changed')
    code=code.replace(line,line+'''
      if(p==7){hit={x,y,I,J,z,-.5*atten};minstep=walk;return walk>=0.;}
    ''')
    h=Path('w6height.cuh').read_text()
    h=h[:h.index('HDEV bool height_base')]+h[h.index('HDEV bool finiteH'):h.index('DEV double dmap')]+h[h.index('KERNEL void retainH'):]
    h=h.replace('double R[8]={},score','double U=0.,dlog=0.,chief=0.,off=0.,lsum=0.;double R[8]={},score')
    h=h.replace('x-=u*z0/p;y-=l*z0/p;','''x-=u*z0/p;y-=l*z0/p;
           if(f==2){
               if(a%6==0){chief=logA;lsum+=l/3.;}
               if(a%6==1){off=l;dlog+=(chief-logA)/3.;}
               if(a%6==2){U+=fabs(l-off)/3.;dlog+=(chief-logA)/3.;}
           }''')
    h=h.replace('res[0]=sqrt(score);','res[0]=sqrt(score);res[5]=U;res[6]=dlog;res[7]=lsum;')
    if 'res[7]=lsum' not in h or 'lsum+=' not in h:raise RuntimeError('finiteH changed')
    code='\n'.join((code,Path('../o6height.cuh').read_text(),h,Path('w6exit.cuh').read_text()))
    return cp.RawModule(code=code,options=FLAGS+('--Ofast-compile=mid',))
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    start=time.monotonic()
    data=dict(device=ident(),params=vars(a),official=False,slots=STATS,columns=NAMES,arms=['finite','rim'],scan=[],runs=[])
    print('W6 exit',data,flush=True)
    eng=PathEngine()
    mod=module()
    def K(label,grid,block,*args):
        params=tuple(cp.int32(x) if type(x)==int else x for x in args)
        mod.get_function(label)(grid,(block,),params)
    src=getstate(a.source)
    initial,_=eng.init([src])
    names,cat=book()
    keylist=['normal']+[s for s in a.groups if s!='normal']
    groups=[]
    for key in keylist:
        g=list(src['glass'])
        for i,glass in enumerate(CASES[key],5):
            if glass:g[i]=glass
        groups.append(g)
    ix=cp.asarray([[names.index(x) for x in row[5:7]] for row in groups],cp.int32)
    targets=cp.repeat(initial,len(groups),axis=0)
    targets[:,52:58]=cat[ix,:3].reshape(len(groups),6)
    targets[:,76:82]=cat[ix,3:].reshape(len(groups),6)
    ref=cp.zeros(1024)
    bad=cp.zeros(1,cp.int32)
    details=cp.empty(12)
    K('prepareH',(1,),64,initial,ref,bad,details)
    pulse(force=True)
    if bad.get().item():raise ValueError('Outside chart or pre-stop failed')
    data['reference']=get(details)
    raw=cp.empty((2*a.samples,len(NAMES)))
    bank=cp.empty((2*a.samples,NV))
    keep=a.keep
    for u,label in enumerate(keylist):
        for band in a.bands:
            counter=cp.zeros(len(STATS),cp.int32)
            err=cp.full(1,1.e50)
            for j in range(0,a.samples,1024):
                step=min(1024,a.samples-j)
                K('endScan',((step+63)//64,),64,j,a.samples,cp.uint32(a.seed),band,initial,
                  targets[u],ref,counter,raw,bank,err)
                pulse()
            if not u and not cp.all(err<1.e-8).item():raise ValueError(('recovery',get(err)))
            selection=cp.empty(2*keep,cp.int32)
            diag=cp.zeros((2*keep,len(NAMES)))
            out=cp.zeros((2*keep,NV))
            K('retainH',(2,),128,2*a.samples,keep,raw,bank,selection,diag,out)
            pulse(force=True)
            chosen=selection.get().tolist()
            entry=dict(family=label+str(band),glass=groups[u],counts=dict(zip(STATS,counter.get().tolist())),
                      selection=chosen,checks=diag.get().tolist(),seeds=out.get().tolist())
            if not u:entry['recover']=get(err)
            print(entry['family'],counter.get().tolist(),chosen,diag[:,2].get().tolist(),flush=True)
            data['scan'].append(entry)
            data['wall_s']=time.monotonic()-start
        save(a.out,data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--groups',nargs='+',choices=list(CASES),default=['normal','f','k','z','p','s'])
    p.add_argument('--bands',type=int,nargs='+',choices=range(6),default=[0,1,2,3,4,5])
    p.add_argument('--samples',type=int,default=8192)
    p.add_argument('--keep',type=int,default=1)
    p.add_argument('--seed',type=int,default=40639)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if not (1<=a.keep<=16 and 16<=a.samples<=262144):raise ValueError()
    main(a)
