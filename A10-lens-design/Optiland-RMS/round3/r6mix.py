"""Three to six simultaneous material changes using a discrete energy.
The two arms use exactly the same spectral tables, masks, scans and steps.
"""
import argparse
from pathlib import Path
import cupy as cp
from o6host import pulse
import r6lag as lib
from r6gpu import read,upload
from r6gpu_search import empty,down
def mixed(opt,anchor,g,use,a):
    archive=read(a.model)
    if archive['source']!='models/f4n5.report.json':raise ValueError('Mismatched anchor')
    lookup=read('glass.json')
    lookup.update(read('runs/q4_catalog.json')['new'])
    if list(lookup)!=archive['catalog']['order']:raise ValueError('Changed catalogue')
    source=archive['variation']
    R=upload(source['reduced_hessian'][a.which])
    S=upload(source['sensitivity'][a.which])
    grad=upload(source['reduced_gradient'])
    mu=upload(source['mu'])
    A=upload(source['contacts'])
    # Reuse the existing optimization module. Only compile small algebra kernels.
    helpers=Path('r6gpu_opt.cu').read_text()
    pre=helpers[helpers.index('using I='):helpers.index('// Right half')]
    aux=Path('r6lag.cu').read_text()
    pre+='\n'+aux[aux.index('constexpr int RM'):aux.index('D int ar(')]
    pre+='\nD double sqr(double x){return x*x;}\n'
    pre+='\n'+aux[aux.index('D double matdist'):aux.index('D double evalchange')]
    pre+='\nD double step_scale(int i){return (i>=12&&i<23)?3.:1.;}\n'
    raw='#define D __device__ __forceinline__\n'+pre+Path('r6mix.cu').read_text()
    mod=cp.RawModule(code=raw,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    n=len(g)
    mat=empty(24,24)
    tab=empty(6,n,5)
    idx=cp.empty((a.variants,84,6),cp.int32)
    status=empty(a.variants,84,4)
    z=empty(84,64)
    stats=empty(84,14)
    def launch(f,grid,b,*args):
        typed=tuple(cp.int32(x) if type(x)==int else cp.float64(x) if type(x)==float else x for x in args)
        mod.get_function(f)(grid,(b,),typed)
    launch('r6cross',(24,),32,R,S,a.penalty,a.shape,mat)
    launch('r6table',((n+127)//128,6),128,anchor,g,use,n,grad,mat,a.trust,tab)
    pulse()
    launch('r6cool',(42,2,a.variants),128,tab,n,mat,a.sweeps,a.finish,a.temp,idx,status)
    pulse()
    launch('r6mixedLift',(84,),1,anchor,g,idx,status,a.variants,S,grad,R,A,mu,
           a.fraction,a.trust,a.penalty,a.shape,z,stats)
    pulse(force=True)
    return z,dict(model_source=a.model,which=a.which,diag=source['diag'],mu=source['mu'],
        columns='mask expectation first_hard last_hard linear quadratic distance mu_min maxstep min_slack energy_error fraction rotation conditional_change'.split(),
        choices=down(idx),order_trace=down(status),proposals=down(stats))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default='runs/r6lag01.json')
    p.add_argument('--which',type=int,choices=(0,1),default=1)
    p.add_argument('--variants',type=int,default=4)
    p.add_argument('--sweeps',type=int,default=7)
    p.add_argument('--finish',type=int,default=3)
    p.add_argument('--temp',type=float,default=.0015)
    p.add_argument('--steps',type=int,default=28)
    p.add_argument('--polish',type=int,default=38)
    p.add_argument('--trust',type=float,default=.80)
    p.add_argument('--penalty',type=float,default=.0006)
    p.add_argument('--shape',type=float,default=.00005)
    p.add_argument('--fraction',type=float,default=1.)
    p.add_argument('--keep',type=int,default=3)
    p.add_argument('--dry',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if min(a.sweeps,a.finish,a.variants)<1:raise ValueError()
    lib.run(a,mixed,('coordinate','expectation'))
