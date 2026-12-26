"""Independent GPU audit. This file is never imported by training.

Use the independent Cartesian ray, eikonal and inverse-stop model in wave.cpp
and aim.hpp, not the forward model of gpu_bundle. The grids are fixed on host.
"""
from base_dg import *
from gpu_runtime import Receipt,digest
from gpu_score import Scalar
import numpy_dg,numpy_field
from quality_dg import disk
import cupy as cp
import hashlib,sys,time
from argparse import ArgumentParser

def source_text():
    wave=(ROOT/'wave.cpp').read_text().split('extern "C" int wave_scan')[0]
    aim=(ROOT/'aim.hpp').read_text().split('extern "C" int aim_disk')[0]
    common='\n'.join(line for line in (wave+aim).splitlines() if not line.startswith('#include'))
    for old,new in [
       ('    D(double v_', '    __device__ D(double v_'),
       ('inline ', '__device__ inline '),
       ('std::copy(z,z+15,o);','for(int i=0;i<15;++i)o[i]=z[i];'),
       ('std::min','fmin'),('std::max','fmax'),('std::abs','fabs'),('std::',''),
       ('det,forward,unit;', 'det,forward,unit,cover[11]{},step[11]{};'),
       ('if(i)out.forward=', 'if(i)out.step[i-1]=len.v*w.v; if(i)out.forward='),
       ('phase=phase+n*len;', 'out.cover[i]=hypot(x.v,y.v); phase=phase+n*len;'),
       ('D tail=(0.-z)/w;', 'out.step[10]=-z.v; D tail=(0.-z)/w;')]:
        require(old in common,'unexpected independent source '+old)
        common=common.replace(old,new)
    return common+'\n'+(ROOT/'gpu_wave.cu').read_text()

def field_grid(n):
    a=np.unique(np.around(np.r_[14.*np.arange(n)/(n-1),9.8],12))
    require(len(a)==n,'field count')
    return a

def vectors(v,fields):
    c,d,n,f,b,e=numpy_dg.data(v)
    h=np.deg2rad(fields)
    # Optical axis, lens geometry and glass rows are only assembled on host.
    bank=np.stack([np.r_[EPD*.5,e,np.sin(t),np.cos(t),0.,c,d,n[1:,k]] for t in h for k in range(3)])
    return bank,c,d,n,f,b,e

def summaries(c,d,heights):
    """Small mechanical calculation, separately on host, identical to the independent NumPy model."""
    use=heights*1.006
    gap=numpy_field.separation(c,d,use)
    try:common=numpy_field.separation(c,d,use,True)
    except ArithmeticError:common=None
    return dict(h_max=heights,gaps=gap,min_gap=min(gap),common=common,common_gap=min(common) if common is not None else None)

class Verify:
    def __init__(self,receipt):
        self.rc=receipt
        self.stats=[]
        code=source_text()
        self.sha=hashlib.sha256(code.encode()).hexdigest()
        self.mod=cp.RawModule(code=code,options=('--std=c++17','--prec-div=true','--prec-sqrt=true'))
        self.freq=np.array([[50.,0.],[0.,50.],[100.,0.],[0.,100.]])
        self.lam=np.array(metadata()['wavelengths'])*1.e-6
    def launch(self,name,n,*args):
        f=self.mod.get_function(name)
        f(((n+127)//128,), (128,), tuple(np.int32(x) if isinstance(x,(int,np.integer)) else x for x in args))
    def trace(self,v,fields,pupil,kind,wave=False,aim=False):
        t=time.perf_counter()
        start=cp.cuda.Event()
        end=cp.cuda.Event()
        start.record()
        bank,c,d,n,f,b,e=vectors(v,fields)
        a=cp.asarray(bank,dtype=cp.float64);xy=cp.asarray(pupil,dtype=cp.float64,order='C')
        N=len(pupil);B=len(bank);nf=len(self.freq)
        dev=cp.cuda.Device().id
        require(bank.shape==(3*len(fields),38) and pupil.shape==(N,2),'packet')
        data=cp.empty((len(fields),3,N,25),dtype=cp.float64)
        h=cp.empty((len(fields),3,N,11),dtype=cp.float64)
        g=cp.empty_like(h)
        info=cp.zeros((B,3),dtype=cp.float64)
        err=cp.zeros(1,dtype=cp.int32)
        self.launch('reference',B,a,B,info,err)
        self.launch('spot',B*N,a,B,xy,N,int(aim),info,data,h,g,err)
        if wave:
            complex_parts=cp.empty((len(fields),3,nf,N,4),dtype=cp.float64)
            self.launch('transfer',B*nf*N,a,B,xy,N,info,data,cp.asarray(self.freq),cp.asarray(self.lam),nf,complex_parts,err)
        else:complex_parts=None
        require(all(q.device.id==dev and q.dtype==cp.float64 for q in [data,h,g,info]+([complex_parts] if wave else [])),
                    'audit expected on device FP64')
        end.record();end.synchronize()
        status=int(err.get()[0])
        report=dict(kind=kind,fields=len(fields),rays=B*N,aim=aim,frequency_trials=B*nf*N if wave else 0,
                    status=status,kernel_event_ms=cp.cuda.get_elapsed_time(start,end),cuda_id=dev,dtype='float64',wall=perf_counter()-t)
        # Angle/colour references cost one full and one stop-only trace each.
        # Include all Newton trials in the separate audit ledger on success.
        report.update(reference_full=B,reference_stop=B)
        if not status:
            report['aim_probes']=int(cp.sum(data[...,21]))+B*N if aim else 0
            report['shifted_rays']=int(cp.sum(complex_parts[...,3])) if wave else 0
            report['full_attempts']=report['shifted_rays']+report['rays']+B
            report['stop_attempts']=report['aim_probes']+B
        self.stats.append(report)
        if status:raise ArithmeticError('independent CUDA ray failure '+str(status))
        return data,h,g,info,complex_parts

    def lattice(self,v):
        p=np.mgrid[-15:16,-15:16].reshape(2,-1)
        xy=np.vstack([p[:,(p*p).sum(axis=0)<=225].T/15.,[0.,0.]])
        fields=np.array([0.,9.8,14.])
        c,d,n,f,b,ep=numpy_dg.data(v)
        r,h,g,info,_=self.trace(v,fields,xy,'original')
        # Use the actual six signed field/edge combinations. This audit also
        # traces other wavelengths of the auxiliaries. Those never enter F.
        _,_,aux,_,_=self.trace(v,np.array([-14.,0.,14.]),np.array([[0.,-1.],[0.,1.]]),'auxiliaries')
        edge=cp.min(aux[:,0],axis=(0,1))
        X=r[:,:,:-1,:2]
        rms=cp.mean(cp.sum((X-r[:,:,-1:,:2])**2,axis=-1))
        center=cp.mean(X,axis=(1,2))
        poly=cp.sqrt(cp.mean(cp.sum((X-center[:,None,None,:])**2,axis=-1),axis=(1,2)))*1000.
        axis=cp.asarray(d if v['free'] else d[:-1])
        vals=cp.stack([rms,cp.zeros((),dtype=cp.float64),cp.sum(cp.minimum(edge-.25,0.)**2),
                       cp.sum(cp.minimum(axis-.1,0.)**2),cp.asarray(min(d[-1]-3.,0.)**2),cp.asarray((f-v['f'])**2)])
        a=vals.get()
        return dict(terms=dict(zip(CNAMES,a)),F=float(np.sum(a)),efl=f,bfl=b,ep=ep,sensor=d.sum(),
                    edge=edge.get(),poly_um=poly.get(),min_step=min(float(cp.min(g)),float(cp.min(edge))),
                    ntrace=6408,used=6396)

    def grid(self,v,nh=41,nr=18,nt=72,aim=False,rim=None):
        angles=field_grid(nh)
        c,d,n,f,b,ep=numpy_dg.data(v)
        xy,w=disk(nr,nt)
        if aim:
            t=2.*np.pi*np.arange(rim)/rim
        else:t=np.arange(nt+1)*(np.pi/nt)
        p=np.vstack([xy,[0.,0.],np.c_[np.sin(t),np.cos(t)]])
        a,height,steps,info,_=self.trace(v,angles,p,'real' if aim else 'dense',aim=aim)
        N=len(w)
        weight=cp.broadcast_to(cp.asarray(w),(nh,3,N))
        if aim:weight=weight*info[0,2]/a[:,:,:N,17]
        X=a[:,:,:N,:2]
        group=weight.sum(axis=2)
        flux=group.sum(axis=1)
        mu=(X*weight[...,None]).sum(axis=2)/group[...,None]
        ctr=cp.sum(mu*group[...,None],axis=1)/flux[:,None]
        poly=cp.sqrt(cp.sum((X-ctr[:,None,None,:])**2*weight[...,None],axis=(1,2,3))/flux)*1.e3
        lat=(cp.max(mu[:,:,1],axis=1)-cp.min(mu[:,:,1],axis=1))*1.e3
        geom=summaries(c,d,cp.max(height,axis=(0,1,2)).get())
        y=poly.get()
        lateral=lat.get()
        area=flux.get()
        pos=a[:,0,N,1].get()
        dist=np.r_[0.,100.*(pos[1:]/(v['f']*np.tan(np.deg2rad(angles[1:])))-1.)]
        return dict(efl=f,bfl=b,epl=ep,angles=angles,poly_um=y,max_poly_um=max(y),avg_poly_um=np.sqrt(np.mean(y*y)),
                 lateral_um=lateral,max_lateral_um=max(lateral),distortion=dist,max_distortion=max(abs(dist)),
                 sensor=d[-1],min_forward=float(cp.min(steps)),ntrace=len(angles)*3*len(p),
                 actual_radius=float(cp.sqrt(info[0,2])),projected_flux=area*np.cos(np.deg2rad(angles))/area[0],
                 max_aim_error=float(cp.max(a[:,:,:,18])),**geom)


    def transfer(self,v,fields,nr,nt):
        c,d,n,f,b,ep=numpy_dg.data(v)
        # Same paraxial radius as wave_dg.stopradius, only for the clipped diagnostic.
        M=np.eye(2)
        for i in range(5):
            ratio=n[i,0]/n[i+1,0]
            M=np.array([[1.,d[i]],[0.,1.]])@np.array([[1.,0.],[c[i]*(ratio-1.),ratio]])@M
        radius=abs(M[0,0])*.5*EPD
        p,w=disk(nr,nt)
        a,h,g,info,z=self.trace(v,fields,p,'wave',wave=True)
        xy=a[:,:,:,:2]
        det=a[:,:,:,12]
        ref=info[::3,0]
        dx=xy[:,:,:,0];dy=xy[:,:,:,1]-ref[:,None,None]
        test=cp.maximum(cp.abs(a[:,:,:,10]+a[:,:,:,6]*dx+a[:,:,:,8]*dy),
                        cp.abs(a[:,:,:,11]+a[:,:,:,7]*dx+a[:,:,:,9]*dy))
        eikonal=float(cp.max(test));unit=float(cp.max(a[:,:,:,14]))
        require(eikonal<1.e-8 and unit<1.e-10 and float(cp.min(det))>0.,'eikonal test')
        W=cp.asarray(w)[None,None,None,:]
        keep=a[:,:,:,5]<=radius**2
        base=z[...,0]+1j*z[...,1]
        plain=cp.sum(base*W,axis=3)
        clipped=cp.sum(base*W*keep[:,:,None,:]*(z[...,2]<=radius**2),axis=3)
        raw=cp.stack([plain,clipped],axis=-1)
        fraction=(keep*cp.asarray(w)).sum(axis=2)
        flux=cp.stack([cp.ones_like(fraction),fraction],axis=-1)
        require(float(cp.min(flux))>0.,'entire pupil clipped')
        otf=raw.sum(axis=1)/flux.sum(axis=1)[:,None,:]
        mono=raw/flux[:,:,None,:]
        require(otf.dtype==cp.complex128 and mono.dtype==cp.complex128,'OTF precision')
        values=otf.get();single=mono.get()
        nh=len(fields)
        return dict(fields=fields,nr=nr,nt=nt,frequency=self.freq,wavelengths_mm=self.lam,flux=fraction.get(),
                   radius=radius,eikonal=eikonal,unit=unit,mtf=abs(values),real=values.real,imag=values.imag,
                   mono=abs(single),mono_real=single.real,mono_imag=single.imag,
                   worst_mtf=abs(values).reshape(nh,2,2,2).min(axis=(0,2)),
                   worst_d=abs(single[:,0]).reshape(nh,2,2,2).min(axis=(0,2)),
                   signed_d=single[:,0,:2*2:2,0].real.min(axis=0))

    def one(self,v,official):
        count=len(self.stats)
        out=dict(F=official['F'],box=official['feasible_box'],dropped=official['terms']['dropped_x10'])
        require(all(official[k]==v[k] for k in ('q','ids','f','free')),'source identity')
        jobs=[('lattice',lambda:self.lattice(v)),('grid41',lambda:self.grid(v)),
              ('grid81',lambda:self.grid(v,81,24,96)),('real21',lambda:self.grid(v,21,14,48,True,112)),
              ('transfer21',lambda:self.transfer(v,field_grid(21),32,104))]
        for name,fn in jobs:
            try:out[name]=fn()
            except ArithmeticError as ex:out[name]=dict(issue=str(ex))
        if 'issue' not in out['lattice']:
            q=out['lattice']
            out['independent_F_error']=q['F']-official['F']
            out['differences']={k:q['terms'][k]-official['terms'][k]for k in CNAMES}
        if 'issue' not in out['grid41']:
            q=out['grid41']
            out.update({k:q[k]for k in ('max_poly_um','avg_poly_um','max_distortion','max_lateral_um','min_gap','common_gap','min_forward')})
            out['valid']=bool(out['box'] and out['dropped']==0 and 'issue' not in out['lattice'] and q['min_gap']>0. and
                     q['common_gap'] is not None and q['common_gap']>0. and q['min_forward']>0. and
                     abs(out.get('independent_F_error',np.inf))<=1.e-10*max(1.,out['F']))
        if 'issue' not in out['real21']:
            q=out['real21']
            out.update(real_max_poly_um=q['max_poly_um'],real_common_gap=q['common_gap'],
                    real_min_forward=q['min_forward'],real_projected_flux=min(q['projected_flux']))
            out['real_valid']=bool(out.get('valid') and q['min_gap']>0. and q['min_forward']>0. and
                     q['common_gap'] is not None and q['common_gap']>0.)
        if 'issue' not in out['transfer21']:
            t=out['transfer21'];m=t['worst_mtf']
            out.update(mtf50=m[0,0],mtf100=m[1,0],signed_d100=t['signed_d'][1])
            fields=t['fields']
            target=sorted(set([0.,9.8,14.]+fields[np.argmin(t['mtf'][:,:,0],axis=0)].tolist()))
            try:
                fine=self.transfer(v,target,48,160)
                out['transfer_check']=fine
                out['quadrature']=np.max(abs(fine['mtf']-t['mtf'][np.searchsorted(fields,target)]),axis=(0,1))
            except ArithmeticError as ex:out['transfer_check']=dict(issue=str(ex))
        out['receipts']=self.stats[count:]
        out['source_sha256']=self.sha
        return out

def archive_result(guard,file,name,author,check):
    """Never revise a shared winner's audit to attach another run's timing."""
    snapshot=guard/'audits'/file.parent.name/name
    dest=file.parent/'gpu_audit'/name
    require(not snapshot.exists(),'duplicate input label')
    save(snapshot/'author.json',author)
    ans=check.one(read(file)[name],read(snapshot/'author.json'))
    save(snapshot/'verification.json',ans)
    def deterministic(path):
        out=read(path)
        if path.name=='author.json':
            for k in ('seconds','cpu'):out.pop(k)
        else:
            for p in out['receipts']:
                for k in ('kernel_event_ms','wall'):p.pop(k)
        return out
    entry=dict(group=file.parent.name,label=name,design=digest(file),pid=os.getpid())
    for k in ['author','verification']:
        source=snapshot/(k+'.json')
        target=dest/(k+'.json')
        if target.exists():
            require(deterministic(target)==deterministic(source),'audit changed on replay '+name+' '+k)
        else:save(target,read(source))
        entry[k]=dict(current=digest(source),canonical=digest(target))
    return ans,entry

def main():
    ap=ArgumentParser()
    ap.add_argument('root',type=Path)
    ap.add_argument('input',type=Path,nargs='+')
    a=ap.parse_args()
    require(os.environ.get('DG_GUARDED')=='1','use gpu_guard')
    rc=Receipt(a.root)
    s=Scalar(rc)
    check=Verify(rc)
    entries=[]
    for file in a.input:
        for name,v in read(file).items():
            ans,entry=archive_result(a.root,file,name,s(v),check)
            entries.append(entry)
            print(name,ans['F'],ans.get('max_poly_um'),ans.get('mtf100'),ans.get('real_valid'),flush=True)
            rc.sync()
    save(a.root/'attest.json',entries)
if __name__=='__main__':main()

