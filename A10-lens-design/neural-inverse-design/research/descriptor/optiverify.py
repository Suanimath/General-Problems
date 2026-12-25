"""A second, independent optical program. Rebuild the prescription in Optiland.
Only the exact three tabulated indices are supported. No refocus, rescale,
ray omission or wavelength-specific relaunch. The manufacturer's dispersions
may differ from the problem's indices, and are audited separately.
"""
from quality_dg import *
from optiland import optic,backend as be
from optiland.materials import IdealMaterial
from optiland.mtf import ScalarFFTMTF
from importlib.metadata import version

W=np.asarray(metadata()['wavelengths'])/1000.
class ThreeLines(IdealMaterial):
    def __init__(self,n):
        self.ior=np.asarray(n)
        super().__init__(float(n[0]))
    def _cache_state(self):return tuple(self.ior)
    def _calculate_n(self,wavelength,**kwargs):
        w=np.asarray(wavelength)
        x=abs(w[...,None]-W)
        idx=x.argmin(axis=-1)
        require(np.max(np.min(x,axis=-1))<1.e-8,'not one of d C F')
        return be.array(np.atleast_1d(self.ior[idx]))
def scalar(v):return float(np.ravel(v)[0])
def make(z,angles=(0.,9.8,14.),epd=EPD):
    require(version('optiland')=='0.7.1','exact version')
    be.set_backend('numpy')
    op=optic.Optic()
    op.surfaces.add(index=0,radius=be.inf,thickness=be.inf)
    R=dict(zip(CURVED,radii(z)))
    N=dict(zip(GLASS,full_indices(z)[:,GLASS].T))
    for i,d in enumerate(thickness(z)):
        kwargs=dict(index=1+i,radius=float(R.get(i,np.inf)),thickness=float(d))
        if i in N:kwargs.update(material=ThreeLines(N[i]))
        if i==5:kwargs.update(is_stop=True)
        op.surfaces.add(**kwargs)
    op.surfaces.add(index=12)
    op.set_aperture(aperture_type='EPD',value=epd)
    op.fields.set_type(field_type='angle')
    for a in angles:op.fields.add(y=float(a))
    for j,w in enumerate(W):op.wavelengths.add(value=float(w),is_primary=j==0)
    return op

def agreement(z,fields=(0.,9.8,14.)):
    op=make(z,fields)
    fp,bi,ep=parax(z)
    p=np.vstack([np.zeros(2),lattice()/15.])
    u=np.array(fields)/max(fields)
    hy=np.repeat(u,len(p))
    hx=np.zeros_like(hy)
    px,py=np.tile(p,(len(fields),1)).T
    allrays=[];per=[];trans=[];diff=[];stops=[];heights=[]
    for k,w in enumerate(W):
        ray=op.trace_generic(hx,hy,px,py,float(w))
        out=np.c_[op.surfaces.x[-1],op.surfaces.y[-1]]
        require(np.isfinite(out).all(),'Optiland lost a ray')
        val=out.reshape(len(u),len(p),2)
        allrays.append(val[:,1:])
        per.append(np.mean(np.sum((val[:,1:]-val[:,:1])**2,axis=-1),axis=1))
        t=ray.i if hasattr(ray,'i') else np.array([1.])
        trans.append(float(min(t)))
        other=trace(z,rows(fields,p),k,False)[0][:,:,0]
        diff.append(float(np.max(abs(out-other))))
        heights.append(np.max(np.hypot(op.surfaces.x[1:-1],op.surfaces.y[1:-1]),axis=1))
        stops.append(np.hypot(op.surfaces.x[6],op.surfaces.y[6]).reshape(len(u),-1).max(axis=1))
    y=np.array(allrays)
    center=y.mean(axis=(0,2))
    poly=1000.*np.sqrt(np.mean(np.sum((y-center[None,:,None,:])**2,axis=-1),axis=(0,2)))
    rec=dict(efl=scalar(op.paraxial.f2()),epd=scalar(op.paraxial.EPD()),epl=scalar(op.paraxial.EPL()),
             efl_error=scalar(op.paraxial.f2())-fp,ep_error=scalar(op.paraxial.EPL())-ep,
             rms2=np.mean(per),mono_um=1000.*np.sqrt(per),poly_um=poly,
             delta_xy=diff,min_weight=trans,required_stop=stops,heights=heights)
    return op,rec
def wave(op,fields,n,line=0,freq=(10.,25.,50.,75.,100.,125.,150.,200.)):
    u=[(0.,float(h)/max(fields)) for h in fields]
    r=ScalarFFTMTF(op,fields=u,wavelength=float(W[line]),num_rays=n,grid_size=2*n,
                   strategy='chief_ray',remove_tilt=False)
    pairs=[];support=[]
    for i in range(len(fields)):
        support.append(int(np.sum(r._pupil_masks[i])))
        v=[]
        for j,b in enumerate([r.freq_tang[i],r.freq_sag[i]]):
            f=np.asarray(b)
            y=np.asarray(r.mtf[i][j])
            require(max(f)>max(freq) and np.min(np.diff(f))>0.,'unexpected frequency axis')
            require(np.isfinite(y).all() and abs(y[0]-1.)<1.e-8,'OTF')
            v.append(np.interp(freq,f,y))
        pairs.append(v)
    return dict(freq=freq,sampling=n,lambda_um=W[line],ts=pairs,min_ts=np.min(pairs,axis=(0,1)),
                angles=fields,mask=support,fn=np.array(r.FNO))
def audit(file,sizes=(96,160),fields=(0.,9.8,14.),lines=(0,)):
    file=Path(file)
    out=file.parent/'optiland';guard=Guard(out)
    a=read(file)
    for i,(name,x) in enumerate(a.items()):
        dest=out/f'{name}.json'
        if dest.exists():
            b=read(dest)
            require(b['q']==x['q'] and b['ids']==x['ids'] and list(sizes)==b['sizes']
                    and list(lines)==b['lines'] and list(fields)==b['fields'],'stale wave data')
            continue
        t=perf_counter();s=process_time()
        z,g=point(x)
        op,b=agreement(z,fields)
        print(name,'dxy',max(b['delta_xy']),'rms2',b['rms2'],'poly',np.round(b['poly_um'],3),flush=True)
        require(max(b['delta_xy'])<2.e-8 and abs(b['efl_error'])<1.e-7 and min(b['min_weight'])>0.,'Optiland discrepancy')
        records=[]
        for line,n in product(lines,sizes):
            guard.tick(i,len(a))
            r=wave(op,fields,n,line)
            records.append(r)
            print('  ',line,n,np.round(r['min_ts'][[2,4]],4),flush=True)
        save(dest,dict(**x,agreement=b,mtf=records,sizes=sizes,lines=lines,fields=fields,
                package=version('optiland'),wall=perf_counter()-t,cpu=process_time()-s))
        guard.tick(i+1,len(a))
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('file')
    p.add_argument('--sizes',type=int,nargs='+',default=[96,160])
    p.add_argument('--lines',type=int,nargs='+',default=[0])
    p.add_argument('--fields',type=float,nargs='+',default=[0.,9.8,14.])
    a=p.parse_args()
    audit(a.file,a.sizes,a.fields,a.lines)
