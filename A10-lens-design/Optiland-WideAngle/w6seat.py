"""Change the actual bonded pair, keeping E3 as a physical stop.
A paired all-air chart uses the same random coordinates and optical budget.
"""
from pathlib import Path
import argparse,time
from w6gpu import cp,get,save,getstate,ident,pulse,upload,lens,NV,FLAGS
from w6morse import host,maximum
from w6opt import Solver
from w6guide import probe,dumpq
from w6blank import controls,adapt
from w6iso import VARIANTS
from w6search import book
COLS='spot_rank shape_rank rms_mm cap edge distortion Tmin R3 stop_ratio edge_metric angle_T c3rear gap c4front c4rear c5front petzval_change matrix_error'.split()
STATS='trials solved coarse_cap matrix_pass aperture_prefilter attempted_rays aiming_iterations whole_pilots retained'.split()
def replace(text,d):
    for a,b in d.items():
        if text.count(a)!=1:raise ValueError(('unexpected source',a,text.count(a)))
        text=text.replace(a,b)
    return text
def optical(code,glue,stop):
    if stop not in (5,6):raise ValueError('stop')
    if glue:
        code=replace(code,{
          'if(k!=6)z[i++]':'if(k!=8)z[i++]',
          'if(k!=5)z[i++]':'if(k!=7)z[i++]',
          'k==6?L.a[5]':'k==8?L.a[7]',
          '16]=k==5?0.':'16]=k==7?0.',
          'if(k==5)continue;':'if(k==7)continue;',
          'if(p==5)continue;':'if(p==7)continue;',
          '||p==6)atten':'||p==8)atten',
          'if(h)h[5]=h[6];':'if(h)h[7]=h[8];'})
    if stop==5:
        code=replace(code,{
          'if(k==6){L.a[32]':'if(k==5){L.a[32]',
          'if(k>=6){U-=':'if(k>=5){U-=',
          'constexpr int last=6;':'constexpr int last=5;',
          'if(p==6){\n          double sx=':'if(p==5){\n          double sx='})
    return code
def patch(code,glue,stop):
    code=optical(code,glue,stop)
    if glue:
        code=replace(code,{
            'R[4]=R[5]=R[6]=R[7]=fmax(R[4],R[7]);':'R[6]=R[7]=R[8]=R[9]=fmax(R[6],R[9]);',
            'if(i!=6){\n    if(i==5){':'if(i!=8){\n    if(i==7){',
            'c[k++]=.999954-a[i]*h[4];c[k++]=.999954-a[i]*h[5];c[k++]=.999954-a[i]*h[7];':
            'c[k++]=.999954-fabs(a[i])*h[6];c[k++]=.999954-fabs(a[i])*h[7];c[k++]=.999954-fabs(a[i])*h[9];',
            'if(i==5)continue;':'if(i==7)continue;',
            'bad=bad||!(a[5]>=0.);':''})
    return adapt(code,controls('fine'))
def kernels(glue,stop):
    h=Path('w6height.cuh').read_text()
    defs=h[:h.index('struct WHSeed')]+h[h.index('DEV double whrand'):h.index('DEV double whmin')]
    test=Path('w6pupil.cuh').read_text()
    test=test[test.index('HDEV bool pupilTest'):test.index('HDEV int pupilSolve')]
    test=replace(test,{
        'R[4]=R[5]=R[6]=R[7]=fmax(fmax(R[4],R[5]),fmax(R[6],R[7]));':
        'R[6]=R[7]=R[8]=R[9]=fmax(fmax(R[6],R[7]),fmax(R[8],R[9]));' if glue else '',
        'if(k!=5){':'if(k!=7){' if glue else '{'})
    sel=h[h.index('KERNEL void retainH'):].replace('if(k==1&&i%2==prev%2)w+=1.e2;','')
    ray=optical(Path('w6ray.cuh').read_text(),glue,stop)
    ray=ray.replace('ef=23.52001,fn=3.800002','ef=23.5200003,fn=3.8000001')
    ray=ray.replace('fmax(5e-5,1.-sq(c*r))','fmax(1.e-10,1.-sq(c*r))')
    src='\n'.join(('' if glue else '#define W6_AIR 1',ray,defs,test,Path('w6seat.cuh').read_text(),sel))
    mod=cp.RawModule(code=src,options=FLAGS+('--Ofast-compile=mid',))
    def K(name,n,t,*args):
        xs=tuple(cp.int32(i) if type(i)==int else cp.float64(i) if type(i)==float else i for i in args)
        mod.get_function(name)((n,),(t,),xs)
    return K
def search(a,doc,src,t0):
    labels,cat=book()
    old=upload(lens(src)).reshape(1,NV)
    K=kernels(a.bond,a.stop)
    N=a.samples
    bank=cp.empty((N,NV));rows=cp.empty((N,len(COLS)))
    for group in a.groups:
        v=old.copy()
        ids=list(src['glass'])
        for name in group.split('+'):
            for j,key in VARIANTS[name].items():
                if j not in (3,4):raise ValueError('only E4 and E5 may change')
                ids[j]=key
                v[0,37+3*j:40+3*j]=cat[labels.index(key),:3]
                v[0,61+3*j:64+3*j]=cat[labels.index(key),3:]
        if a.bond and ids[3]==ids[4]:raise ValueError('duplicate cemented media')
        cnt=cp.zeros(len(STATS),cp.int32)
        reg=cp.full(1,1.e32)
        for off in range(0,N,1024):
            K('seatStart',(min(N-off,1024)+63)//64,64,old,v,N,off,cp.uint32(a.seed),int(a.bond),
                a.stop,a.reward,cnt,rows,bank,reg)
            pulse()
        if reg.item()>1.e-8:raise ValueError(('algebraic recovery',get(reg)))
        diag=cp.zeros((2*a.keep,len(COLS)));idx=cp.empty(2*a.keep,cp.int32)
        seeds=cp.zeros((2*a.keep,NV))
        K('retainH',2,128,N,a.keep,rows,bank,idx,diag,seeds)
        pulse()
        ix=host(idx)
        entry=dict(family=group,glass=ids,selection=ix,check=host(diag),seeds=host(seeds),
           stats=dict(zip(STATS,host(cnt))),identity=get(reg))
        doc['scan'].append(entry)
        doc['wall_s']=time.monotonic()-t0
        print('group',group,entry['stats'],ix,entry['check'][0][2:6],flush=True)
        save(a.out,doc)


def optimize(a,doc,src,t0):
    work=[]
    for pack in doc['scan']:
        if pack['family'] not in a.groups:continue
        for i,j in enumerate(pack['selection']):
            if j>=0:
                work.append(dict(family=pack['family'],glass=pack['glass'],id=j,arm=doc['arms'][i%2],x=pack['seeds'][i]))
    if not work:return
    change=lambda s:patch(s,a.bond,a.stop)
    eng=Solver(guide=True,air=not a.bond,adapt=change)
    for offset in range(0,len(work),a.batch):
        batch=work[offset:offset+a.batch]
        x=cp.asarray([w['x'] for w in batch],cp.float64)
        z=cp.empty((len(x),eng.nz));y=cp.empty_like(x)
        eng.K('init0',(len(x),),1,x,y,z)
        recovery=maximum(x-y)
        if recovery>1.e-9:raise ValueError(('chart',recovery))
        q,_=probe(eng,x,0)
        rec=dict(rows_in=batch,chart_error=recovery,initial=dumpq(q))
        print('start',offset,len(batch),host(q[:,8]),host(q[:,11]),flush=True)
        eng.K('setguide',(1,),1,a.guide)
        _,_,hist=eng.epoch(x,a.steps,.55,1.e-6,1.e-10)
        q,_=probe(eng,x,0);rec['warm']=dumpq(q)
        best,bq,h=eng.epoch(x,a.polish,.40,5.e-8,1.e-13)
        rec.update(eng.report(x,best,bq,h))
        for row in rec['rows']:row['last_step']=row.pop('history')[-1]
        if maximum(best[:,37:85]-y[:,37:85])>1.e-12:raise ArithmeticError('materials changed')
        if a.bond and (maximum(best[:,7]-best[:,8])>1.e-12 or maximum(best[:,23])>1.e-12):
            raise ArithmeticError('missing cement')
        winner=rec['winner']
        print('opt',offset,winner,host(bq[:,8]),host(bq[:,10]),flush=True)
        if winner>=0:
            dest=Path(a.out).with_suffix('.opt'+str(offset)+'.json')
            save(dest,dict(rec['rows'][winner]['best'],source=a.out,glass=batch[winner]['glass'],
               quality=rec['rows'][winner]['feasible_quality'],air34=True,cemented45=a.bond,
               physical_stop=True,stop_surface=a.stop,geometry_layout='seat45' if a.bond else 'air'))
        doc['runs'].append(rec);doc['wall_s']=time.monotonic()-t0
        save(a.out,doc)
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    t0=time.monotonic()
    src=getstate(a.source)
    if src.get('air34') or None in src['glass']:raise ValueError('real bonded reference')
    doc=dict(params=vars(a),device=ident(),official=False,columns=COLS,
             arms=['spot','pupil'],scan=[],runs=[])
    print('seat',doc,flush=True)
    if a.resume:
        tmp=getstate(a.resume)
        if any(tmp['params'][k]!=getattr(a,k) for k in ('source','bond','stop','seed','keep','samples','reward')):
            raise ValueError('mismatched run')
        doc['scan']=tmp['scan']
    else:search(a,doc,src,t0)
    if not a.scan:optimize(a,doc,src,t0)
    doc.update(wall_s=time.monotonic()-t0)
    save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='runs/w6blank2.best.json')
    p.add_argument('--bond',action='store_true')
    p.add_argument('--stop',type=int,choices=[5,6],default=5)
    p.add_argument('--out',required=True)
    p.add_argument('--samples',type=int,default=16384)
    p.add_argument('--seed',type=int,default=847)
    p.add_argument('--reward',type=float,default=.00018)
    p.add_argument('--groups',nargs='+',default=['src','k1','s3','s2','ir+k1','hg+k2'])
    p.add_argument('--scan',action='store_true')
    p.add_argument('--keep',type=int,default=1)
    p.add_argument('--steps',type=int,default=15)
    p.add_argument('--polish',type=int,default=38)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--guide',type=int,choices=[0,1,2],default=2)
    p.add_argument('--resume')
    a=p.parse_args()
    if not (1<=a.keep<=16 and 1<=a.samples<=131072):raise ValueError('quotas')
    main(a)

