"""Solve rear positive-height branches at fixed first-order and Petzval data.
A paired full finite-ray vs colour-matrix ranker, followed by CUDA optimization.
"""
import time,argparse
from pathlib import Path
from w6gpu import FLAGS,cp,get,ident,pulse,save,getstate,NV,unpack
from w6path import PathEngine
from w6guide import probe,dumpq
from w6search import book
STATS='trials positive_chart roots both under_power_cap primary_pass distinct_checked aperture_rays finite_complete screen_clear retained_domain'.split()
NAMES='control_proxy pupil_proxy rms_mm cap edge distortion min_color_bulk petzval_error scaled_abcd_error shape_step amplitude i j root minimum spectral_score roots sample'.split()
ARMS=('paraxial','finite')
def module():
    # Save coordinates, outgoing direction and optical depth at the last
    # *fixed* interface. No backwards or paraxial aiming for the finite test.
    code=Path('w6ray.cuh').read_text()
    line='if(h)h[p]=x*x+y*y;'
    if code.count(line)!=1:raise ValueError('Trace code changed')
    code=code.replace(line,line+'''
      if(p==7){hit={x,y,I,J,z,-.5*atten};minstep=walk;return walk>=0.;}
    ''')
    code+='\n'+Path('../o6height.cuh').read_text()+'\n'+Path('w6height.cuh').read_text()
    return cp.RawModule(code=code,options=FLAGS+('--Ofast-compile=mid',))
def cases(key,gl):
    x=gl[4:]
    catalog={'normal':x,'flip78':[x[0],x[1],x[3],x[2]],'flip56':[x[1],x[0],x[2],x[3]],
           'flip67':[x[0],x[2],x[1],x[3]],'flip58':[x[3],x[1],x[2],x[0]],
           'flip68':[x[0],x[3],x[2],x[1]],'flip57':[x[2],x[1],x[0],x[3]],
           'grey5':[x[3],x[1],x[2],x[3]],'grey6':[x[0],x[3],x[2],x[3]],
           'grey7':[x[0],x[1],x[3],x[3]],'high5':['SUMITA:K-PSFn2',x[1],x[2],x[3]],
           'high7':[x[0],x[1],'SUMITA:K-PSFn215',x[3]]}
    return gl[:4]+catalog[key]
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    start=time.monotonic()
    data=dict(device=ident(),params=vars(a),official=False,slots=STATS,columns=NAMES,arms=ARMS,scan=[],runs=[])
    print('W6 height branches',data,flush=True)
    eng=PathEngine()
    mod=module()
    def K(label,grid,block,*args):
        params=tuple(cp.int32(x) if type(x)==int else x for x in args)
        mod.get_function(label)(grid,(block,),params)
    src=getstate(a.source)
    initial,_=eng.init([src])
    names,cat=book()
    keylist=['normal']+[s for s in a.groups if s!='normal']
    groups=[cases(key,src['glass']) for key in keylist]
    ix=cp.asarray([[names.index(x) for x in row] for row in groups],cp.int32)
    # Pick literal glass rows, keep the front section exactly as supplied by
    # the source. Every downstream surface is reconstructed in generateH.
    targets=cp.repeat(initial,len(groups),axis=0)
    targets[:,49:61]=cat[ix[:,4:],:3].reshape(len(groups),12)
    targets[:,73:85]=cat[ix[:,4:],3:].reshape(len(groups),12)
    ref=cp.zeros(1024)
    bad=cp.zeros(1,cp.int32)
    details=cp.empty(12)
    K('prepareH',(1,),64,initial,ref,bad,details)
    pulse(force=True)
    print('reference H',get(details),bad.get().tolist(),flush=True)
    if bad.get().item():raise ValueError('Outside chart or pre-stop failed')
    data['reference']=get(details)
    raw=cp.empty((2*a.samples,len(NAMES)))
    bank=cp.empty((2*a.samples,NV))
    keep=a.keep
    for u,label in enumerate(keylist):
        counter=cp.zeros(len(STATS),cp.int32)
        err=cp.full(15,1.e50)
        for j in range(0,a.samples,4096):
            step=min(4096,a.samples-j)
            K('generateH',((step+63)//64,),64,j,a.samples,cp.uint32(a.seed),initial,
              targets[u],ref,counter,raw,bank,err)
            pulse()
        if not u:
            K('verifyH',(1,),32,err,bad)
            pulse()
            data['recover']=get(err)
            print('recover original',get(err),flush=True)
            if bad.get().item():raise RuntimeError('At least one of the 15 height charts did not recover the reference')
        selection=cp.empty(2*keep,cp.int32)
        diag=cp.zeros((2*keep,len(NAMES)))
        out=cp.zeros((2*keep,NV))
        K('retainH',(2,),128,2*a.samples,keep,raw,bank,selection,diag,out)
        pulse(force=True)
        chosen=selection.get().tolist()
        entry=dict(family=label,glass=groups[u],counts=dict(zip(STATS,counter.get().tolist())),selection=chosen,
                      checks=diag.get().tolist(),seeds=out.get().tolist())
        print(label,entry['counts'],chosen,flush=True)
        data['scan'].append(entry)
        data['wall_s']=time.monotonic()-start
        save(a.out,data)
    del bank,raw
    if a.scan:return
    run_opt(eng,a,data,start)
def run_opt(eng,a,data,start):
    items=[]
    for g in data['scan']:
        if g['family'] not in a.groups:continue
        for j,idx in enumerate(g['selection']):
            if a.first_only and j%2:continue
            if idx>=0:items.append((g['family'],g['glass'],data['arms'][j%2],idx,g['seeds'][j]))
    if not items:print('No physical starts');return
    for offset in range(0,len(items),a.batch):
        work=items[offset:offset+a.batch]
        s=cp.asarray([v[-1] for v in work],cp.float64)
        qc,_=probe(eng,s,0)
        rec=dict(cases=[v[:-1] for v in work],initial=dumpq(qc),offset=offset)
        print('input',offset,[(x['proxy'],x['slack']) for x in rec['initial']],flush=True)
        eng.K('setguide',(1,),1,a.guide)
        _,_,hist=eng.epoch(s,a.steps,.6,1.e-6,1.e-10)
        qc,_=probe(eng,s,0)
        rec.update(warm=dumpq(qc),history=hist[-1].get().tolist())
        best,bq,h=eng.epoch(s,a.polish,.45,1.e-7,1.e-13)
        rec.update(eng.report(s,best,bq,h))
        win=rec['winner']
        print('end',offset,win,[(r['quality']['proxy'],r['quality']['slack']) for r in rec['rows']],flush=True)
        if win!=-1:
            row=rec['rows'][win]
            dest=Path(a.out).with_suffix('.c'+str(offset)+'.json')
            save(dest,dict(row['best'],glass=work[win][1],quality=row['feasible_quality'],
                  source=a.out,stop_surface=5,physical_stop=True))
            print('winner',dest,work[win][:4],row['feasible_quality'],flush=True)
        data['runs'].append(rec)
        data['wall_s']=time.monotonic()-start
        save(a.out,data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--groups',nargs='+',default=['normal','flip78','flip56','flip67','flip58','flip68','flip57','grey5','grey6','grey7','high5','high7'])
    p.add_argument('--samples',type=int,default=16384)
    p.add_argument('--keep',type=int,default=2)
    p.add_argument('--seed',type=int,default=40639)
    p.add_argument('--guide',type=int,choices=[0,1,2],default=2)
    p.add_argument('--steps',type=int,default=12)
    p.add_argument('--polish',type=int,default=24)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--out',required=True)
    p.add_argument('--resume')
    p.add_argument('--first-only',action='store_true')
    p.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if a.samples<15 or not 1<=a.keep<=16:raise ValueError()
    if a.resume:
        if Path(a.out).exists():raise FileExistsError(a.out)
        data=getstate(a.resume)
        data.update(device=ident(),followup=vars(a),runs=[])
        run_opt(PathEngine(),a,data,time.monotonic())
    else:main(a)
