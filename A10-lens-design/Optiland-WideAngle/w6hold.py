"""Optical stop constraints via exact elimination in the pupil relay.
A paired physical release test. The score target is always recomputed
with no guiding terms or extra release conditions. CUDA only.
"""
from pathlib import Path
import argparse,time
from w6gpu import cp,get,getstate,save,ident,pulse,unpack
from w6guide import probe,dumpq
from w6opt import Solver

def adjust(code):
    place='double A=1,B=0,C=0,D=1,X=0,U=1,n=1;'
    if code.count(place)!=1:raise ValueError('chart changed')
    add=r'''
    // This is active only in paired variations / trials. L holds a copy
    // of the current lens, including its physical A*, B* at the stop.
    if((blockIdx.x&1)&&holdP>0){
       double A=1.,B=0.,C=0.,D=1.;
       double a=L.n[1],b=L.a[16]/a;
       for(int j=1;j<=4;j++){
          double t=L.n[3*(j>>1)+1],r=(j%2)?1.:t;
          double p=(t-1.)*L.a[j]*((j&1)?-1.:1.);
          if(j==1)p=0.;
          C-=p*A;D-=p*B;
          A+=C*L.a[j+16]/r;B+=D*L.a[j+16]/r;
       }
       double y=A-B*(1.-a)*L.a[1];
       if(holdP>1){
          y=(L.a[36]-B)/b;
          L.a[1]=(A-y)/(B*(1.-a));
       }
       L.a[0]=(y-L.a[35])/((a-1.)*(B+b*y));
    }
    '''
    return ('__device__ int holdP=0;\nextern "C" __global__ void holdSet(int h){holdP=h;}\n'
            +code.replace(place,add+place)+r'''
    KERNEL void holdCheck(const Lens*before,const Lens*after,double*diag){
       int b=blockIdx.x;
       double a=before[b].a[35],u=before[b].a[36],j=after[b].a[35],v=after[b].a[36];
       double*p=diag+6*b;
       p[0]=a;p[1]=j;p[2]=j-a;p[3]=u;p[4]=v;p[5]=v-u;
    }
    ''')
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    src=getstate(a.source)
    inputs=[r for r in src['scan'] if r['family'] in a.groups]
    items=[]
    for r in inputs:
        for arm in a.select:
            if r['selection'][arm]>=0:
                if None in r['glass']:raise ValueError('virtual material')
                items.append((r['family']+('a' if arm==0 else 'b'),r['glass'],r['seeds'][arm]))
    if not items:raise ValueError('no candidates in this group')
    t=time.monotonic()
    doc=dict(params=vars(a),device=ident(),official=False,
        arms=['unrestricted','hold stop A' if a.hold==1 else 'hold stop A and B'],
        constraints='A0 A1 A1-A0 B0 B1 B1-B0',runs=[])
    e=Solver(guide=True,adapt=adjust)
    for off in range(0,len(items),a.batch):
        jobs=items[off:off+a.batch]
        s=cp.repeat(cp.asarray([r[2] for r in jobs],cp.float64),2,0)
        ns=len(s)
        raw,_=probe(e,s,0)
        p=dict(tags=[r[0] for r in jobs],glass=[r[1] for r in jobs],initial=dumpq(raw),offset=off)
        print('starts',p['tags'],flush=True)
        before=s.copy()
        e.K('holdSet',(1,),1,a.hold)
        e.K('setguide',(1,),1,2)
        _,_,h0=e.epoch(s,a.warm,.54,2.e-6,1.e-10)
        e.K('setguide',(1,),1,0)
        _,_,h1=e.epoch(s,a.stay,.4,6.e-7,1.e-12)
        e.K('holdSet',(1,),1,0)
        diag=cp.empty((ns,6))
        e.K('holdCheck',(ns,),1,before,s,diag)
        test=cp.all(cp.abs(diag[1::2,2])<2.e-9)
        if a.hold==2:test=test&cp.all(cp.abs(diag[1::2,5])<2.e-9)
        if not test.item():raise ValueError(('hold failed',diag.get().tolist()))
        raw,_=probe(e,s,0)
        p.update(checks=diag.get().tolist(),locked=dumpq(raw),positions=[unpack(get(v)) for v in s],
                 after_warm=h0[-1].get().tolist(),after_stay=h1[-1].get().tolist())
        print('held',[(v['proxy'],v['slack']) for v in p['locked']],flush=True)
        best,bq,h=e.epoch(s,a.release,.4,1.e-7,1.e-13)
        p.update(e.report(s,best,bq,h))
        for i,x in enumerate(p['rows']):
            x['glass']=jobs[i//2][1]
        win=p['winner']
        if win!=-1:
            v=p['rows'][win]
            save(Path(a.out).with_suffix('.c'+str(off)+'.json'),
                 dict(v['best'],glass=v['glass'],quality=v['feasible_quality'],
                      source=a.out,stop_surface=5,physical_stop=True))
        print('released',win,[(x['feasible_quality']['proxy'],x['quality']['slack']) for x in p['rows']],flush=True)
        doc['runs'].append(p);doc['wall_s']=time.monotonic()-t;save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--groups',nargs='+',required=True)
    p.add_argument('--hold',type=int,choices=(1,2),default=2)
    p.add_argument('--warm',type=int,default=15)
    p.add_argument('--stay',type=int,default=16)
    p.add_argument('--release',type=int,default=40)
    p.add_argument('--batch',type=int,default=2)
    p.add_argument('--select',type=int,nargs='+',choices=(0,1),default=[0])
    main(p.parse_args())

