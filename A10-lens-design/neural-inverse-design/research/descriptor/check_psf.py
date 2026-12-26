"""PSF / aiming falsification checks. No optimized candidates are produced."""
from physical_psf import *
from scipy.special import j0,j1
from importlib.metadata import version

def airy(nr,nt,dx=.0005,n=200):
    q,w=disk(nr,nt);ap=EPD/(2*CODE_F);lam=LAM[0]
    det=np.full(len(q),ap**2);x,r=grid(n,dx)
    shift=np.array([dx*3,-dx*5])
    y=spectral_psf(ap*q,-(ap*q)@shift,w,det,lam,n,dx)
    b=2.*np.pi*ap*np.hypot(x[:,None]-shift[0],x[None,:]-shift[1])/lam
    ref=np.pi*(ap*dx/lam)**2*np.divide(2*j1(b),b,out=np.ones_like(b),where=b>0.)**2
    err=np.max(abs(ref-y));require(err<1.e-9,'Airy pointwise discrepancy')
    y=spectral_psf(ap*q,np.zeros(len(q)),w,det,lam,n,dx)
    d=moments_psf(y,dx,1.)
    arg=2.*np.pi*ap*np.array(d['radii_um'])*1.e-3/lam
    expected=1-j0(arg)**2-j1(arg)**2
    t=lam*np.asarray(d['freq'])/(2.*ap)
    mtf=2.*(np.arccos(t)-t*np.sqrt(1.-t*t))/np.pi
    leak=1.-d['energy']
    require(0.<leak<.025 and np.max(abs(mtf-d['mtf']))<=leak+1.e-9,'disk MTF and tail mass')
    return dict(nr=nr,nt=nt,n=n,dx=dx,psf=d,shift_error=err,ee=expected,mtf=mtf,
                ee_error=max(abs(expected-d['ee'])),max_mtf_error=np.max(abs(mtf-d['mtf'])))

def trace_checks(z,guard):
    rs=true_stop(z)
    p,w=disk(8,32)
    errs=[];df=[]
    for h,k in product([0.,9.8,14.],range(3)):
        a=driver(z,h,k,0.);q=aimed(a,p)
        x=q[:,22:24]/rs;u=aimed(a,x,rs)
        errs.append([np.max(abs(u[:,:15]-q[:,:15])),np.max(abs(p-u[:,15:17])),
                     np.max(abs(q[:,:15]-scan(a,p)))])
        t=1.e-5
        C=np.stack([(aimed(a,x+e)[:,22:24]-aimed(a,x-e)[:,22:24])/(2.*t)
                  for e in t*np.eye(2)],axis=-1)
        df.append(max(abs(np.linalg.det(C)/aimed(a,x)[:,17]-1.)))
        if guard:guard.tick(0,1)
    require(np.max(errs)<1.e-8 and max(df)<1.e-7,'aiming and differential')
    return dict(max_error=np.max(errs,axis=0),max_fd=max(df))

def check_one(y,guard):
    z,g=point(y);rs=true_stop(z);entries=[]
    r=real_check(z,[0.,9.8,14.],guard=guard)
    t=trace_checks(z,guard)
    for h in [0.,9.8,14.]:
        ref=measure(z,h,48,160)
        for radius in (0.,rs):
            lo,A=image_at(z,h,radius,72,272,guard=guard)
            hi,B=image_at(z,h,radius,112,448,guard=guard)
            e=hi['poly']['energy']
            require(.96<e<1.001,'insufficient energy or sampling')
            l1=np.sum(abs(A-B))/np.sum(B)
            require(l1<.001,'integration alias')
            d=dict(h=h,stop=radius,coarse=lo,fine=hi,l1=l1)
            if not radius:
                a=ref['mtf'][:,0].reshape(2,2).T
                d.update(mtf_discrepancy=np.max(abs(a-hi['poly']['mtf'])),overlap=ref)
                require(d['mtf_discrepancy']<.01,'convolution disagreement')
            entries.append(d)
    return dict(source=y,psf=entries,real=r,checks=t)

def test():
    root=DATA/'LD01a';guard=Guard(root)
    v=root/'airy.json'
    if not v.exists():
        a=[airy(72,272),airy(112,448)]
        save(v,dict(finufft=version('finufft'),records=a))
    for src,i in [('DG31','trial_38'),('DG06','trial_35'),('DG15','public_2')]:
        d=root/f'{src}_{i}.json'
        if not d.exists():
            start=process_time();ts=perf_counter()
            out=check_one(read(DATA/src/'candidates.json')[i],guard)
            save(d,dict(**out,cpu=process_time()-start,wall=perf_counter()-ts))
        a=read(d)
        print(d.name,a['checks'],max(row['l1'] for row in a['psf']),
              max(row.get('mtf_discrepancy',0.) for row in a['psf']),a['real']['max_rms'],flush=True)
        guard.tick(0,1)
if __name__=='__main__':test()

