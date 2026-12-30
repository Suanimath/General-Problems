"""Per-chart paired shortlist and true-ray refinement using d6restart."""
from pathlib import Path
import argparse,json
from d6gpu import cp,ints,transfer,host,read,alloc,pulse,ident
import d6gpu as d
import d6gpu_atlas as atlas
import d6restart
from d6split import section
from H7.prior import ANCHORS

def select(a):
    out=Path('runs')/(a.tag+'.seeds.json')
    if out.exists() or not a.tag.startswith('d6gpu_') or '/' in a.tag:raise ValueError('tag')
    names,cat,ban,*_=d.inputs()
    pre=read(a.prior)
    tab=pre['tasks']['d']
    src=[read('models/'+k+'.json') for k in ANCHORS]
    if names!=tab['names'] or [v['ids'] for v in src]!=tab['ids'] or any(v['slot']!=10 for v in src):
        raise ValueError('wrong archive')
    order=['physical','hybrid']
    doc=dict(official=False,anchors=d.ANCHORS,sources=ANCHORS,groups=order,stages=[],
        start=atlas.CLOCK(),device=ident(),catalog_names=names,meters=atlas.METERS,
        prior_job=pre['job'],params=vars(a),fields='FC_residual ABCD_closure domain_index')
    seed=Path('d6gpu_seed.cu').read_text()
    code=section(seed,'__device__ inline double sq6','__device__ inline bool before6')
    code+=section(seed,'__device__ inline bool exchange6','extern "C" __global__ void seeds6')
    code+=Path('d6h7.cu').read_text()
    mod=cp.RawModule(code=code,backend='nvrtc',options=d.FLAGS)
    def K(key,blocks,nt,*data):
        mod.get_function(key)(blocks,(nt,),tuple(cp.int32(t) if type(t)==int else t for t in data))
    n=len(cat)
    valid=alloc(n);cnt=cp.zeros(1,cp.int32)
    K('unique6',((n+127)//128,),128,cat,n,ban,valid,cnt)
    labels=ints([[names.index(k) for k in row] for row in tab['ids']])
    glass=cat[labels].reshape(4,6)
    st=transfer([p['state'][:8] for p in src])
    old=transfer([p['z'] for p in src])
    pri=cp.stack([ints(tab['ranked'][k]) for k in order],axis=1)
    dim=a.neighbors+1
    options=cp.concatenate((cp.broadcast_to(labels[:,None,:,None],(4,2,2,1)),pri[:,:,:,:a.neighbors]),axis=3)
    if not cp.all(valid[options[:,:,:,1:]]==1).item():raise ValueError('illegal alternative')
    if not cp.all(glass==transfer(tab['query']).reshape(4,6)).item():raise ValueError('anchor spectra')
    price=cp.empty((8,dim,dim))
    K('h7pairs',((dim*dim+127)//128,8),128,n,dim,options,cat,st,glass,price)
    L=a.pairs
    I=alloc((8*L,2));X=cp.empty((8*L,9));stats=cp.empty((8*L,3))
    flag=cp.zeros(1,cp.int32)
    K('h7select',(8,),1,dim,L,options,cat,st,glass,old,price,I,X,stats,flag)
    pulse()
    if flag.item() or not cp.all(cp.isfinite(X)).item():raise ArithmeticError('ABCD exchange')
    if not cp.all(ban[I]==0).item():raise ValueError('blocked pair')
    if not cp.all(cp.any(cat[I].reshape(4,2*L,6)!=glass[:,None,:],axis=2)).item():
        raise ValueError('unchanged pair')
    sl=cp.repeat(ints(a.charts),2*L)
    doc.update(index=host(I),seed_states=host(X),slots=host(sl),domains=host(options),
        matrix_check=host(stats),max_closure=host(stats[:,1].max()),unique=cnt.item(),selected=atlas.CLOCK())
    print('pairs',doc['max_closure'],doc['unique'],flush=True)
    with out.open('x') as f:json.dump(doc,f,allow_nan=False)
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--tag',required=True)
    p.add_argument('--prior',default='../Optiland-WideAngle/runs/w6h7prior3.json')
    p.add_argument('--neighbors',type=int,default=36,choices=range(12,97))
    p.add_argument('--pairs',type=int,default=12,choices=range(4,49))
    p.set_defaults(charts=[10,10,10,10],warm=38,fine=28,final=25)
    a=p.parse_args()
    d6restart.main(select(a),a.tag)
