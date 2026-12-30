"""Relocate one element's optical power across a neighbouring gap.
All first-order root solving, finite aperture rejection and ranking on GPU.
"""
import argparse,time
from pathlib import Path
from w6gpu import FLAGS,cp,get,ident,pulse,save,getstate,NV
from w6path import PathEngine
from w6search import book,GREY
from w6height import run_opt
COLUMNS=('merit rms_mm cap edge distortion Tmin local_matrix system_matrix track petz '
         'curvature_move left right sigma split_gap share power oriented_i oriented_j '
         'oriented_k root nroots draw returned borrowed').split()
COUNT='trials merge lengths roots restored exact system pupil_rays complete clear near usable'.split()
GROUPS=['567','765','678','876']
def kernels():
    code=Path('w6ray.cuh').read_text()
    line='if(h)h[p]=x*x+y*y;'
    if code.count(line)!=1:raise RuntimeError('trace checkpoints')
    code=code.replace(line,line+'''
      if(p==7){hit={x,y,I,J,z,-.5*atten};minstep=walk;return walk>=0.;}
    ''')
    code+='\n'+'\n'.join(Path(p).read_text() for p in ('../o6height.cuh','../o6reflow.cuh','w6height.cuh','w6reflow.cuh'))
    mod=cp.RawModule(code=code,options=FLAGS+('--Ofast-compile=mid',))
    def launch(k,n,b,*args):
        pars=tuple(cp.int32(x) if type(x)==int else x for x in args)
        mod.get_function(k)((n,),(b,),pars)
    return launch

def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    start=time.monotonic()
    data=dict(device=ident(),params=vars(a),official=False,columns=COLUMNS,
              arms=['free','petzval'],scan=[],notes=[],runs=[])
    print('W6 reflow',data,flush=True)
    eng=PathEngine()
    if a.resume:
        previous=getstate(a.resume)
        data.update(scan=previous['scan'],notes=previous['notes'])
        run_opt(eng,a,data,start)
        return
    K=kernels()
    z=getstate(a.source)
    initial,_=eng.init([z])
    labels,g=book()
    gl=z['glass']
    ids=cp.asarray([labels.index(x) for x in gl],cp.int32)
    extra=['SUMITA:K-PSFn2','SUMITA:K-PSFn1','SUMITA:K-PSFn215','SCHOTT:P-SF68',
           'OHARA:L-BBH1','MISC:Vogt-5ppm','OHARA:S-NSL3','MISC:Rubin-clear']
    pool=cp.asarray([labels.index(x) for x in gl[3:]+extra if x in labels],cp.int32)
    ref=cp.zeros(1024)
    bad=cp.zeros(1,cp.int32)
    info=cp.empty(12)
    K('prepareH',1,64,initial,ref,bad,info)
    pulse(force=True)
    if bad.get().item():raise RuntimeError('reference')
    data['reference']=get(info)
    total=a.samples
    raw=cp.empty((2,total,len(COLUMNS)))
    for name in a.groups:
        group=GROUPS.index(name)
        counter=cp.zeros((2,len(COUNT)),cp.int32)
        errors=cp.zeros((2,3))
        for off in range(0,total,4096):
            step=min(4096,total-off)
            K('wrSample',(step+63)//64,64,initial,ref,ids,g,pool,len(pool),len(labels),
              labels.index(GREY),group,a.mode,cp.uint32(a.seed),off,total,errors,counter,raw)
            pulse()
        b=2*a.keep
        which=cp.full(b,-1,cp.int32)
        diag=cp.zeros((b,len(COLUMNS)))
        state=cp.zeros((b,NV))
        rows=cp.zeros((b,8),cp.int32)
        K('wrKeep',2,128,initial,ids,g,group,total,a.keep,raw,diag,state,which,rows,bad)
        pulse(force=True)
        if bad.get().item():raise RuntimeError('failed to reconstruct selected candidate')
        indices=which.get().tolist()
        notes=dict(group=name,counts=[dict(zip(COUNT,r)) for r in counter.get().tolist()],
                max_errors=errors.get().tolist(),checks=diag.get().tolist(),indices=indices)
        data['notes'].append(notes)
        print(name,notes['counts'],indices,flush=True)
        states=state.get().tolist()
        keys=rows.get().tolist()
        for i,r in enumerate(indices):
            if r<0:continue
            block=dict(family=name,glass=[labels[k] for k in keys[i]],selection=[-1,-1],seeds=[None,None])
            block['selection'][i%2]=r
            block['seeds'][i%2]=states[i]
            data['scan'].append(block)
        data['wall_s']=time.monotonic()-start
        save(a.out,data)
    del raw
    if a.scan:return
    run_opt(eng,a,data,start)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--out',required=True)
    p.add_argument('--groups',choices=GROUPS,nargs='+',default=GROUPS)
    p.add_argument('--mode',type=int,choices=range(4),default=1)
    p.add_argument('--samples',type=int,default=131072)
    p.add_argument('--keep',type=int,default=2)
    p.add_argument('--seed',type=int,default=85417)
    p.add_argument('--guide',type=int,choices=[0,1,2],default=2)
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--polish',type=int,default=24)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--resume')
    p.add_argument('--first-only',action='store_true')
    p.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not 1<=a.keep<=16 or not 1<=a.samples<=1048576:raise ValueError()
    main(a)
