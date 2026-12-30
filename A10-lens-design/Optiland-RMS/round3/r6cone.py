"""Conditional, paired raw-index continuation from f4n5; CUDA only.
Use ../../o6submit.sh. Fixed five optical contacts only for the predictor,
then all inequalities are re-evaluated and the active set is free to change.
"""
import argparse
from pathlib import Path
import time
import r6lag as L
from o6host import cp,pulse
from r6gpu_search import Batch,kernel,empty,down,budget
CS,RC,RK=19,42,28
def build(arch=False,prefix=False,active=None,extra=''):
    helpers=Path('r6gpu_opt.cu').read_text()
    aux=Path('r6lag.cu').read_text()
    pre=helpers[helpers.index('using I='):helpers.index('// Right half')]
    pre+=aux[aux.index('constexpr int RM'):aux.index('D double incstep(')]
    if active:
        pre=pre.replace('RA=5, RK=28','RA=40, RK=63')
    elif arch:
        pre=pre[:pre.index('D int ar(')].replace('RA=5, RK=28','RA=4, RK=27')
        pre+='D int ar(int i){return i==0?12:i==1?13:i==2?5:11;}\n'
    pre+='\nD double sqr(double x){return x*x;}\n'
    pre+=aux[aux.index('D double matdist'):aux.index('D double evalchange')]
    pre+='\nD double step_scale(int i){return (i>=12&&i<23)?3.:1.;}\n'
    code='#define D __device__ __forceinline__\n'+pre+Path('r6cone.cu').read_text()+Path('r6archive.cu').read_text()
    if prefix:
        m=Path('r6prefix.cu').read_text()
        if active:
            m=m.replace('((b&1)?penalty',('((1)?penalty' if active=='hard' else '((0)?penalty'))
            code+=Path('r6free.cu').read_text()
        code+=m
    return cp.RawModule(code=code+'\n'+extra,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))

def model(opt,mod,z,p,a):
    b=len(z);n=len(p)*30
    U=empty(b,RC,RC);S=empty(b,RK,CS);V=empty(b,CS,n);Q=empty(b,CS,CS)
    W,A,bad=L.batch42(opt,z,p)
    diag=cp.zeros((b,8),cp.float64)
    mod.get_function('cgram')((RC*RC,b),(128,),(W,n,U))
    kernel(mod,'ckkt',b,(U,A,a.ridge,bad,S,diag))
    mod.get_function('cproj')(((n+127)//128,CS,b),(128,),(W,S,n,V))
    mod.get_function('cmetric')((CS*CS,b),(128,),(V,S,n,a.ridge,a.price,Q))
    pulse()
    return Q,S,A,diag

def archive(opt,mod,at=15):
    from zipfile import ZipFile
    from array import array
    def loadpart(archive,key,shape):
        data=archive.read(key+'.npy')
        if (not data.startswith(b'\x93NUMPY\x01\x00v\x00') or
            b"'descr': '<f8'" not in data[:128] or b"'fortran_order': False" not in data[:128] or
            ("'shape': "+str(shape)).encode() not in data[:128]):raise ValueError('incompatible archive')
        buf=array('B',data[128:])
        v=empty(*shape)
        if len(buf)!=v.nbytes:raise ValueError('byte count')
        v.data.copy_from_host(buf.buffer_info()[0],v.nbytes)
        return v
    with ZipFile('models/p4Long.npz','r') as f:
        x=loadpart(f,'x',(16,43))
        y=loadpart(f,'score',(16,))
    z=empty(1,64)
    kernel(mod,'arch6',1,(x,at,z),threads=1)
    check=Batch(opt,5,1,(16,32,128),1.e3,0.)
    _,_,_,q=check.evaluate(z)
    _,A,_=L.batch42(opt,z,check.p)
    info=empty(47)
    kernel(mod,'arcstats',1,(z,q,y[at:],A,info),threads=1)
    pulse(force=True)
    print('archived spectral relaxation',down(info),down(z[0,24:42]),flush=True)
    if q[0,3].item():raise RuntimeError('untraceable archival reconstruction')
    return z,dict(origin=f'models/p4Long.npz:x[{at}]',virtual=True,columns='archived_score M score RMS min_slack failed score_minus_archive contacts[40]',info=down(info),state=down(z))

def method(opt,anchor,g,use,a):
    mod=build(a.archive,a.prefix)
    if a.archive:anchor,initial=archive(opt,mod)
    n=len(g);b=12*a.width
    grid=(4,8,20)
    batch=Batch(opt,5,b,grid,2.e4,6.e-7)
    ref=Batch(opt,5,1,(7,14,48),2.e4,6.e-7)
    Q,S,A,diag=model(opt,mod,anchor,ref.p,a)
    nom=cp.empty((a.width,6),cp.int32)
    v=empty(a.width,6)
    kernel(mod,'cnominate',6,(Q,anchor,g,use,n,a.width,a.skip,a.trust,nom,v),shared=n*8)
    pulse(force=True)
    print('root',down(diag),down(nom),flush=True)
    if cp.any(nom<0).item(): raise RuntimeError('Empty forced family')
    doc=dict(root=down(diag),first=down(nom),cost=down(v),fixed_optical_predictor=[12,2,16,21,11],
        fields='failed normalized_KKT equality_error before fixed_prediction variable_prediction min_slack min_mu',
        grid=grid,material_coordinates='raw F d C',anchor_metric=down(Q),stages=[])
    if a.archive:
        doc.update(archive=initial,fixed_optical_predictor=[12,13,5,11])
    z=cp.broadcast_to(anchor,(b,64)).copy()
    if a.prefix:
        held=cp.full((b,6),-1,dtype=cp.int32)
        plan=cp.empty((b,2),cp.int32)
        cost=empty(b,6)
        ids=cp.empty((b,6*a.sweeps),cp.int32);w=empty(b,6*a.sweeps)
        report=cp.zeros((b,12),cp.float64)
        doc.update(prefix_fields='fixed_pred joint_pred min_slack min_mu norm fraction lens target',
            correction_fields='penalized mean_square_um min_slack failed')
        for epoch in range(6):
            for j in range(a.stages):
                Q,S,A,diag=model(opt,mod,z,batch.p,a)
                if j==0:
                    kernel(mod,'npick',b,(z,g,use,n,nom,Q,epoch,held,plan,cost))
                    if cp.any(plan<0).item():raise ValueError('No available position or material')
                left=a.stages-j
                kernel(mod,'nmove',b,(z,g,use,n,held,plan,Q,S,A,left,a.sweeps,a.radius,a.scale,report,ids,w))
                pulse()
                row=dict(depth=epoch,remaining=left,diagnostics=down(diag),held=down(held),
                         predicted=down(report[:,:8]),plan=down(plan))
                if j==0:row.update(conditional_cost=down(cost))
                _,quality=batch.optimize(z,a.corrections,3,.85)
                row.update(quality=down(quality),after=down(z))
                doc['stages'].append(row)
            print('depth',epoch,'pair 1',down(plan[:2]),down(quality[:2]),flush=True)
        check=empty(b,3)
        kernel(mod,'cnreal',b,(z,g,use,n,anchor,check),threads=1)
        if cp.any(check[:,0]!=0.).item():raise ValueError('noncatalogue')
        doc['final_material_check']=down(check)
        doc['trace_budget']=budget(opt)
        return z,doc
    for i in range(a.stages):
        left=a.stages-i
        Q,S,A,diag=model(opt,mod,z,batch.p,a)
        ids=cp.empty((b,6*a.sweeps),cp.int32);w=empty(b,6*a.sweeps)
        kernel(mod,'cstep',b,(z,g,use,n,nom,Q,S,A,left,a.sweeps,a.radius,a.scale,diag,w,ids))
        pulse()
        row=dict(remaining=left,diagnostics=down(diag),vertices=down(ids),weights=down(w),before=down(z))
        if left==1:
            check=empty(b,3)
            kernel(mod,'cnreal',b,(z,g,use,n,anchor,check),threads=1)
            if cp.any(check[:,0]!=0.).item() or cp.any(check[:,1]<1).item():raise ValueError('noncatalogue')
            doc['final_material_check']=down(check)
        else:
            _,qual=batch.optimize(z,a.corrections,3,.85)
            row.update(quality=down(qual),after=down(z))
        doc['stages'].append(row)
        print('stage',i,'first pair',down(diag[:2]),flush=True)
    doc['trace_budget']=budget(opt)
    return z,doc

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--width',type=int,default=2)
    p.add_argument('--skip',type=int,default=0)
    p.add_argument('--sweeps',type=int,default=24)
    p.add_argument('--stages',type=int,default=6)
    p.add_argument('--corrections',type=int,default=3)
    p.add_argument('--scale',type=float,default=.55)
    p.add_argument('--radius',type=float,default=.2)
    p.add_argument('--trust',type=float,default=.9)
    p.add_argument('--ridge',type=float,default=.00004)
    p.add_argument('--price',type=float,default=.00004)
    p.add_argument('--keep',type=int,default=3)
    p.add_argument('--steps',type=int,default=24)
    p.add_argument('--polish',type=int,default=35)
    p.add_argument('--dry',action='store_true')
    p.add_argument('--radau',action='store_true')
    p.add_argument('--archive',action='store_true')
    p.add_argument('--prefix',action='store_true')
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    if not (0<a.radius<=1 and 1<=a.stages<=32 and 1<=a.sweeps<=256 and 1<=a.width<=12 and a.keep<=6*a.width):raise ValueError(a)
    L.run(a,method,('easy first','hard first') if a.prefix else ('linear oracle','segment oracle'))

