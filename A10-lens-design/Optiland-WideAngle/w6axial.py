"""Five-element rear section with independent chromatic and shape targets.
Same entrance bundle from the E3 side of the real glass-glass aperture.
Use w6height.py --resume for the follow-up with the same OTF budget.
"""
import time,argparse
from pathlib import Path
from w6gpu import FLAGS,cp,get,ident,pulse,save,getstate,NV
from w6path import PathEngine
from w6search import book
from w6height import STATS,ARMS
NAMES='paraxial finite rms_mm cap edge distortion min_color_bulk response_error scaled_abcd_error shape_step amplitude triple ttl root minimum spectral_score roots sample'.split()
GROUPS={
 'normal':{},'grey5':{5:'MISC:Rubin-grey'},'grey6':{6:'MISC:Rubin-grey'},
 'crown':{4:'SUMITA:K-PFK90',5:'MISC:Rubin-grey',6:'SCHOTT:SF66'},
 'match':{4:'MISC:Rubin-lowiron',5:'MISC:Rubin-grey',6:'SCHOTT:SF66'},
 'ftl':{4:'OHARA:FTL8',5:'MISC:Rubin-grey',6:'SCHOTT:SF66'},
 'iron':{4:'MISC:Rubin-lowiron'},'nsl':{4:'OHARA:S-NSL2'},
 'high5':{5:'SUMITA:K-PSFn2'},'high7':{7:'SUMITA:K-PSFn215'},
 'cluster':{4:'OHARA:S-NSL2',5:'SUMITA:K-PSFn2',6:'CDGM:H-ZLAF69',7:'SUMITA:K-PSFn215'},
 'pair':{5:'SUMITA:K-PSFn1',6:'SUMITA:K-GFK70'},'fcd':{6:'HOYA:FCD515'},
 'flint':{5:'SUMITA:K-PSFn2',6:'SUMITA:K-GFK70',7:'OHARA:L-BBH1'}}
def module(override=None):
    code=Path('w6ray.cuh').read_text()
    line='if(h)h[p]=x*x+y*y;'
    if code.count(line)!=1:raise ValueError('shoot')
    code=code.replace(line,line+'''
      if(p==6){hit={x,y,i,j,z,-.5*atten};minstep=walk;return walk>=0.;}
    ''')
    src=Path('w6height.cuh').read_text()
    parts=(code,Path('../o6height.cuh').read_text(),Path('../o6axial.cuh').read_text(),
           src[:src.index('HDEV bool height_base')].replace('fmax(h[4],h[7])','h[4]'),
           src[src.index('DEV double dmap'):src.index('KERNEL void generateH')],
           src[src.index('KERNEL void retainH'):],override if override is not None else Path('w6axial.cuh').read_text())
    return cp.RawModule(code='\n'.join(parts),options=FLAGS+('--Ofast-compile=mid',))
def main(a,override=None,label_override=None):
    if Path(a.out).exists():raise FileExistsError(a.out)
    start=time.monotonic()
    data=dict(device=ident(),params=vars(a),official=False,slots=STATS,columns=NAMES,arms=ARMS,scan=[],runs=[],
            geometry='fixed E1-E3, variable E4-E8; same physical stop',
            inverses=['P+W(F-C)','W(F-d)+W(C-d)'])
    if label_override is not None:data.update(label_override)
    print('W6 joint chromatic inversion',data,flush=True)
    eng=PathEngine()
    mod=module(override)
    def K(label,grid,block,*args):
        params=tuple(cp.int32(x) if type(x)==int else x for x in args)
        mod.get_function(label)(grid,(block,),params)
    src=getstate(a.source)
    initial,_=eng.init([src])
    names,cat=book()
    keylist=['normal']+[s for s in a.groups if s!='normal']
    groups=[[GROUPS[k].get(i+1,x) for i,x in enumerate(src['glass'])] for k in keylist]
    ix=cp.asarray([[names.index(x) for x in row] for row in groups],cp.int32)
    targets=cp.repeat(initial,len(groups),axis=0)
    targets[:,46:61]=cat[ix[:,3:],:3].reshape(len(groups),15)
    targets[:,70:85]=cat[ix[:,3:],3:].reshape(len(groups),15)
    ref=cp.zeros(1024);ax=cp.zeros(256)
    bad=cp.zeros(1,cp.int32)
    details=cp.empty(12);adiag=cp.empty(6)
    K('prepareH',(1,),64,initial,ref,bad,details)
    K('prepA',(1,),1,initial,ax,adiag)
    pulse(force=True)
    print('reference',get(adiag),bad.get().tolist(),flush=True)
    if bad.get().item():raise ValueError('front section')
    data.update(reference=get(details),axial=get(adiag))
    raw=cp.empty((2*a.samples,len(NAMES)))
    bank=cp.empty((2*a.samples,NV))
    keep=a.keep
    for u,label in enumerate(keylist):
        counter=cp.zeros((2,len(STATS)),cp.int32)
        err=cp.full(112,1.e50)
        for j in range(0,a.samples,4096):
            step=min(4096,a.samples-j)
            K('sampleA',((step+63)//64,),64,j,a.samples,cp.uint32(a.seed),initial,
               targets[u],ref,ax,counter,raw,bank,err)
            pulse()
        if not u:
            summary=cp.empty(4)
            K('verifyA',(1,),1,err,bad,summary)
            pulse()
            data.update(recover=get(err),recovery=get(summary))
            print('recover reference',get(summary),flush=True)
            if bad.get().item():raise RuntimeError('reference check')
        for m,key in enumerate(('P','C')):
            selection=cp.empty(2*keep,cp.int32)
            diag=cp.zeros((2*keep,len(NAMES)))
            out=cp.zeros((2*keep,NV))
            K('retainH',(2,),128,a.samples,keep,raw[m*a.samples:],bank[m*a.samples:],selection,diag,out)
            pulse(force=True)
            chosen=selection.get().tolist()
            entry=dict(family=label+key,glass=groups[u],counts=dict(zip(STATS,counter[m].get().tolist())),
                  selection=chosen,checks=diag.get().tolist(),seeds=out.get().tolist())
            print(entry['family'],entry['counts'],chosen,flush=True)
            data['scan'].append(entry)
            data['wall_s']=time.monotonic()-start
            save(a.out,data)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--groups',nargs='+',default=list(GROUPS))
    p.add_argument('--samples',type=int,default=16384)
    p.add_argument('--keep',type=int,default=1)
    p.add_argument('--seed',type=int,default=476)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if a.samples<112 or a.samples%2 or not 1<=a.keep<=16:raise ValueError()
    main(a)
