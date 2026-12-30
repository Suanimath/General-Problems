"""Helpers for GPU-only paired three-surface-power continuation."""
from o6host import cp,pulse
HEADER='merit glass0 glass1 glass2 dmatrix length delta_petz dFC_axial_mm dFC_lateral_mm y_mean_mm initial_gaussian initial_real gaussian real power1 power2 power3 accepted'
COUNTS='draws sampled pilot_rays dual_solved verified_matrix other_rays other_complete clear near ranked'.split()
def launch(mod,name,blocks,threads,*args):
    aa=tuple(cp.int32(x) if type(x)==int else x for x in args)
    mod.get_function(name)((blocks,) if type(blocks)==int else blocks,(threads,),aa)
def family(mod,q,g,valid,fail,stride):
    test=cp.zeros((3,10))
    launch(mod,'lkCheck',1,32,q,test,fail)
    pool=cp.full((3,96),-1,cp.int32)
    launch(mod,'lkFamily',((len(g)+3)//4,3),128,q,len(g),g,stride,valid,pool)
    pulse(force=True)
    print('chart',fail.item(),test.get().tolist(),flush=True)
    if fail.item() or cp.any(pool<0).item():raise ArithmeticError('charts or local spectra')
    return dict(independent='separate CUDA propagation, same physical input',
                chart_fields='d_matrix curvature gaussian pilot_mm y_mm deriv_gauss deriv_ray abs_grad rays axis_x',
                chart=test.get().tolist(),pool=pool.get().tolist()),pool
def rank(mod,mode,rows,total,keep,counter):
    pick=cp.full((keep,2),-1,cp.int32)
    tot=cp.zeros(2,cp.int32)
    launch(mod,'lkTop',2,128,rows,total,keep,int(mode==5),pick,tot)
    pulse()
    lengths=tot.get().tolist()
    vals=counter.get().tolist()
    record=dict(mode=mode,counts=[dict(zip(COUNTS,k)) for k in vals],found=lengths,selected=[])
    print('rank',mode,lengths,vals,flush=True)
    return record,min(lengths),pick
def cli(p):
    p.add_argument('--out',required=True)
    p.add_argument('--seed',type=int,default=373421)
    p.add_argument('--it',type=int,default=6)
    p.add_argument('--blend',type=float,default=.975)
    p.add_argument('--stretch',type=float,default=1.)
    p.add_argument('--samples',type=int,default=16384)
    p.add_argument('--chunk',type=int,default=1024)
    p.add_argument('--top',type=int,default=5)
    p.add_argument('--charts',nargs='+',type=int,choices=range(6),default=[0,1,2,3])
    a=p.parse_args()
    if not 1<=a.top<=64 or not 0.<a.blend<=1. or not 16<=a.samples<=262144 or not 0<=a.it<=32:
        raise ValueError('limits')
    return a
