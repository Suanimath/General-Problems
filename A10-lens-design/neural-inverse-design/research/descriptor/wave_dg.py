"""Scalar image audit on one fixed plane. No wavelength-specific recentring.
A hard stop is modeled only as clipping the prescribed input beam. Its output
is different from a full object-side vignetting model with arbitrary beam extent.
"""
from quality_dg import *
from kernel import nd
WAVE=ct.CDLL(str(ROOT/'libwave.so'))
WAVE.wave_scan.argtypes=[nd,ct.c_int,nd,nd]
WAVE.wave_pair.argtypes=[nd,ct.c_int,nd,nd,ct.c_double,ct.c_double,nd]
WAVE.wave_scan.restype=WAVE.wave_pair.restype=ct.c_int
FREQ=np.array([[50.,0.],[0.,50.],[100.,0.],[0.,100.]])
def stopradius(z):
    return abs(trace(z,EMPTY,0,False)[1][78])*.5*EPD
def driver(z,h,line,ref):
    c=np.zeros(11);c[CURVED]=.01*z[:10]
    epl=parax(z)[2]
    theta=np.deg2rad(h)
    return np.r_[.5*EPD,epl,np.sin(theta),np.cos(theta),ref,c,thickness(z),full_indices(z)[line]]
def scan(a,p):
    require(p.ndim==2 and p.shape[1]==2 and len(a)==38,'scan shape')
    o=np.empty((len(p),15))
    err=WAVE.wave_scan(a,len(p),p,o)
    if err:raise ArithmeticError(f'wave scan failed {err}')
    return o
def pairs(a,p,r,s):
    o=np.empty((len(p),3))
    require(p.shape==(len(r),2) and r.shape[1]==15,'pair shape')
    err=WAVE.wave_pair(a,len(p),p,r,float(s[0]),float(s[1]),o)
    if err:raise ArithmeticError(f'wave overlap failure {err}')
    return o
def checks(z,h,line,a,p,r):
    X,_=trace(z,rows([h],p),line,False)
    dx=np.max(abs(X[...,0]-r[:,:2]))
    # Differential eikonal identity: grad_p L = -(ds/dp)^T (intercept-reference).
    U=r[:,6:10].reshape(-1,2,2)
    dL=r[:,10:12]+np.einsum('iab,ia->ib',U,r[:,:2]-np.array([0.,a[4]]))
    err=np.max(abs(dL));unit=np.max(r[:,14]);det=np.min(r[:,12])
    require(dx<3.e-10 and err<5.e-10 and unit<1.e-11 and det>0.,'wave identity')
    return [dx,err,unit,det,np.min(r[:,13])]
def measure(z,h,nr=25,nt=80,freq=FREQ,check=True):
    p,w=disk(nr,nt);p=np.ascontiguousarray(p)
    radius=stopradius(z)
    ref=scan(driver(z,h,0,0.),np.zeros((1,2)))[0,1]
    checksums=[];flux=[];first=[];second=[];cond=[]
    waves=np.asarray(metadata()['wavelengths'])*1.e-6
    for k,lam in enumerate(waves):
        a=driver(z,h,k,ref)
        r=scan(a,p)
        if check:checksums.append(checks(z,h,k,a,p,r))
        wt=np.stack([w,w*(r[:,5]<=radius**2)])
        flux.append(wt.sum(axis=1))
        d=r[:,:2]-np.array([0.,ref])
        first.append(wt@d)
        second.append(wt@np.sum(d*d,axis=1))
        v=[]
        for shift in freq:
            g=pairs(a,p,r,shift*lam)
            b=g[:,1]*np.exp((2j*np.pi/lam)*g[:,0])
            v.append([w@b,wt[1]@(b*(g[:,2]<=radius**2))])
        cond.append(v)
    flux=np.array(flux)
    tot=flux.sum(axis=0)
    centers=np.sum(first,axis=0)/tot[:,None]
    rms=np.sqrt(np.maximum(0.,np.sum(second,axis=0)/tot-np.sum(centers*centers,axis=1)))*1.e3
    raw=np.array(cond)
    mtf=abs(raw.sum(axis=0)/tot)
    single=abs(raw/flux[:,None,:])
    return dict(h=h,radius=radius,ref=ref,rms_um=rms,flux=flux[:,1],mtf=mtf,
                mono=single,real=raw.real,imag=raw.imag,checksums=checksums)
def across(z,h,nr,nt,freq=FREQ,check=True,guard=None):
    data=[]
    for ang in h:
        data.append(measure(z,ang,nr,nt,freq,check))
        if guard:guard.tick(0,1)
    t=np.array([v['mtf'] for v in data])
    m=np.array([v['mono'] for v in data])
    return dict(data=data,nr=nr,nt=nt,freq=freq,stop=data[0]['radius'],
                min_flux=np.min([v['flux'] for v in data]),
                rms_max_um=np.max([v['rms_um'] for v in data],axis=0),
                mono_min=m.min(axis=0),min_mtf=t.min(axis=0),
                worst_mtf=t.reshape(len(h),-1,2,2).min(axis=(0,2)),
                worst_d=m[:,0].reshape(len(h),-1,2,2).min(axis=(0,2)))
def assess(root,sources,counts,angles,guard):
    todo=list(product(sources,counts))
    for i,((src,n),(nr,nt)) in enumerate(todo):
        dest=root/f'{src}_{n}_r{nr}_{nt}.json'
        if dest.exists():continue
        v=read(DATA/src/'candidates.json')[f'trial_{n}']
        z,g=point(v)
        actual(z,g)
        t=process_time()
        x=across(z,angles,nr,nt,guard=guard);x.update(src=src,num=n,angles=angles,cpu=process_time()-t)
        save(dest,x)
        print(dest.stem,*np.round(x['rms_max_um'],3),round(x['min_flux'],4),np.round(x['worst_mtf'].ravel(),3),np.round(x['worst_d'][:,0],3),round(x['cpu'],2),flush=True)
        guard.tick(i+1,len(todo))
def pilot():
    root=DATA/'DG19';guard=Guard(root)
    src=[('DG06',35),('DG14',0),('DG18',49),('DG18',35),('DG18',4),('DG14',34),('DG17',1),('DG18',15)]
    assess(root,src,[(18,56),(32,104)],np.array([0.,9.8,14.]),guard)
if __name__=='__main__':pilot()
