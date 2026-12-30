"""Geometry, spectra and three finite bundles at fixed d transfer, in CUDA."""
import argparse,time
from pathlib import Path
from w6gpu import FLAGS,cp,get,ident,pulse,save,getstate,NV
from w6path import PathEngine
from w6search import book
from w6height import run_opt
from o6lock import cli,launch,rank,family,HEADER
def kernels():
    code=Path('w6ray.cuh').read_text()
    shooter=code[code.index('DEV bool shoot('):code.index('DEV void maxpos(')]
    line='if(h)h[p]=x*x+y*y;'
    if code.count(line)!=1:raise RuntimeError('trace checkpoints')
    def crop(text,k):
        return text.replace(line,line+'''
      if(p=='''+str(k)+'''){hit={x,y,I,J,z,-.5*atten};minstep=walk;return walk>=0.;}
        ''')
    code=crop(code,7)+'\n'+crop(shooter,9).replace('bool shoot(','bool wlPrefix(')
    code+='\n'+shooter.replace('bool shoot(','bool wlComplete(')
    code+='\n'+'\n'.join(Path(p).read_text() for p in ('../o6height.cuh','../o6reflow.cuh',
              '../o6lock.cuh','../o6lockgen.cuh','w6height.cuh','w6lock.cuh'))
    return cp.RawModule(code=code,options=FLAGS+('--Ofast-compile=mid',))
def main(a):
    t=time.monotonic()
    if Path(a.out).exists():raise FileExistsError(a.out)
    a.groups=['E678-'+str(m) for m in a.charts]
    doc=dict(device=ident(),params=vars(a),official=False,arms=['spectral','finite'],
             columns=(HEADER+' d_check rms_mm cap edge distortion Tmin left_shift right_shift id chart').split(),
             notes=[],scan=[],runs=[])
    print('W6 Lock',doc,flush=True)
    eng=PathEngine()
    if a.resume:
        prev=getstate(a.resume)
        for k in ('scan','notes','reference'):doc[k]=prev[k]
        run_opt(eng,a,doc,t)
        return
    mod=kernels()
    z=getstate(a.source);base,_=eng.init([z])
    gl=z['glass'];labels,g=book()
    ids=cp.asarray([labels.index(x) for x in gl],cp.int32)
    ref=cp.zeros(1024);q=cp.zeros(512);bad=cp.zeros(1,cp.int32)
    info=cp.empty(12);diag=cp.zeros(12)
    n=len(labels)
    valid=cp.ones(n,cp.int32)
    active=cp.arange(n,dtype=cp.int32)
    launch(mod,'prepareH',1,64,base,ref,bad,info)
    launch(mod,'wlInit',1,32,base,ids,q,bad)
    launch(mod,'wlCompare',1,32,base,q,diag,bad)
    pulse(force=True)
    doc['reference'],pool=family(mod,q,g,valid,bad,6)
    doc['reference'].update(sensor_diff_mm=get(diag),heights=get(info),source=z)
    save(a.out,doc)
    N=a.samples;rows=cp.empty((2,N,28))
    for mode in a.charts:
        counter=cp.zeros((2,10),cp.int32)
        common=(q,g,pool,active,n,mode,a.seed,a.stretch)
        for off in range(0,N,a.chunk):
            size=min(a.chunk,N-off)
            launch(mod,'wlDraw',((size+63)//64,2),64,base,ref,*common,a.it,a.blend,N,off,size,rows,counter)
            pulse()
        note,count,pick=rank(mod,mode,rows,N,a.top,counter)
        doc['notes'].append(note)
        if not count:continue
        values=cp.empty((2*count,NV))
        subset=cp.empty((2*count,28))
        launch(mod,'wlSave',1,128,base,*common,N,count,rows,pick,values,subset,bad)
        pulse()
        if bad.item() or not cp.all(cp.isfinite(values)).item():raise ArithmeticError('replay')
        note['selected']=subset.get().tolist()
        for i,(r,s) in enumerate(zip(note['selected'],values.get().tolist())):
            glass=gl[:5]+[labels[int(h)] for h in r[1:4]]
            block=dict(family='E678-'+str(mode),glass=glass,selection=[-1,-1],seeds=[None,None])
            block['selection'][i%2]=int(r[26]);block['seeds'][i%2]=s
            doc['scan'].append(block)
        doc['wall_s']=time.monotonic()-t
        save(a.out,doc)
    save(a.out,doc)
    del rows
    if not a.scan:run_opt(eng,a,doc,t)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='runs/w6blank2.best.json')
    p.add_argument('--guide',type=int,default=2)
    p.add_argument('--steps',type=int,default=14)
    p.add_argument('--polish',type=int,default=25)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--resume')
    p.add_argument('--first-only',action='store_true')
    p.add_argument('--scan',action='store_true')
    main(cli(p))
