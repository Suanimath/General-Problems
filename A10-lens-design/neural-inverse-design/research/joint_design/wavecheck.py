"""Independent checks inside the same version of Optiland.

The d, F and C spot centroids all refer to a single fixed image plane.
Scalar FFT MTF is reported only at the d wavelength, without refocusing.
"""
from official import *
from optiland.mtf import ScalarFFTMTF
from time import process_time

def sample(q,g,spec=BASE_SPEC,xy=True):
    op=make(q,g,spec)
    table=[]
    h=[]
    for w in WAVES:
        out=[]
        for hx,hy in list(op.fields.get_field_coords())[2:]:
            op.trace(hx,hy,w,16,'uniform')
            out.append(np.column_stack((op.surfaces.x[-1],op.surfaces.y[-1])))
            require(np.all(np.isfinite(out[-1])),'lost ray')
            h.append(np.sqrt(op.surfaces.x[1:-1]**2+op.surfaces.y[1:-1]**2).max(axis=1))
        table.append(out)
    p=np.asarray(table)
    u=p.mean(axis=2)
    y=u.mean(axis=0)
    mono=1000*np.sqrt(np.mean(np.sum((p-u[:,:,None,:])**2,axis=-1),axis=2))
    poly=1000*np.sqrt(np.mean(np.sum((p-y[None,:,None,:])**2,axis=-1),axis=(0,2)))
    return op,dict(mono_um=mono,centroids=u,poly_um=poly,heights=np.max(h,axis=0),xy=p if xy else None)

def mtf(op,n,frequencies=(10.,25.,50.,75.,100.,150.,200.)):
    fields=[(0.,float(hy)) for hx,hy in list(op.fields.get_field_coords())[2:]]
    m=ScalarFFTMTF(op,fields=fields,wavelength=WAVES[1],num_rays=n,grid_size=2*n,
                  strategy='chief_ray',remove_tilt=False)
    vals=[];mask=[]
    for i in range(len(fields)):
        vs=[]
        mask.append(int(np.sum(m._pupil_masks[i])))
        for axis,fr in enumerate((m.freq_tang[i],m.freq_sag[i])):
            f=np.asarray(fr)
            y=np.asarray(m.mtf[i][axis])
            require(f[-1]>max(frequencies) and np.min(np.diff(f))>0.,'frequency support')
            require(np.isfinite(y).all() and abs(y[0]-1.)<1.e-8,'zero frequency')
            vs.append(np.interp(frequencies,f,y))
        vals.append(vs)
    return dict(fractions=fields,pupil=n,grid=2*n,wavelength=WAVES[1],frequencies=frequencies,
           valid_pupil=mask,minimum=np.min(vals,axis=(0,1)),ts=vals)

def run(file,sizes=(96,160),xy=True):
    check_version()
    file=Path(file);out=file.parent/'waves'
    records=read(file);guard=Guard(out)
    for i,(key,u) in enumerate(records.items()):
        dest=out/(key+'.json')
        if dest.exists():
            old=read(dest)
            require(old['q']==u['q'] and old['glasses']==u['glasses'] and
                    tuple(old['sizes'])==tuple(sizes),'stale wavefront entry')
            continue
        t=perf_counter();s=process_time()
        op,v=sample(u['q'],u['glasses'],u.get('spec',BASE_SPEC),xy)
        curves=[]
        for n in sizes:
            curves.append(mtf(op,n))
            guard.tick(i,len(records))
        z=dict(**v,q=u['q'],glasses=u['glasses'],sizes=sizes,mtf=curves,
               seconds=perf_counter()-t,cpu=process_time()-s)
        save(dest,z)
        print(key,np.round(v['poly_um'],3),[(a['pupil'],np.round(a['minimum'][[2,4]],4).tolist()) for a in curves],flush=True)
        guard.tick(i+1,len(records))
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('file',type=Path)
    p.add_argument('--sizes',type=int,nargs='*',default=[96,160])
    opt=p.parse_args()
    run(opt.file,opt.sizes)

