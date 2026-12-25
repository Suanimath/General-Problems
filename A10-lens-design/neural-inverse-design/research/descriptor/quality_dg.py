"""Independent fixed-plane, full-color image diagnostics. No sampling during selection."""
from dgopt import *
from argparse import ArgumentParser

@lru_cache(maxsize=10)
def disk(nr,nt):
    t=np.arange(nt)*(2.*np.pi/nt)
    x,w=np.polynomial.legendre.leggauss(nr)
    p=(np.sqrt(.5+.5*x)[:,None,None]*np.c_[np.sin(t),np.cos(t)]).reshape(-1,2)
    return p,np.repeat(.5*w/nt,nt)

def actual(z,g):
    require(np.max(abs(z[19:]-catalog()[0][g].T.ravel()))<1.e-12,'catalog mismatch')

def dense(z,g,f=CODE_F,nr=12,nt=40,nh=21,h=None,buff=.006,epd=EPD):
    """One d-line entrance pupil and sensor shared by d,C,F. The stop is
    only a location in the author's entrance-pupil model. Report the actual
    clearance required there, with an independent check for equal-stop clipping.
    """
    actual(z,g)
    if h is None:h=np.unique(np.round(np.r_[np.linspace(0.,14.,nh),9.8],12))
    h=np.asarray(h)
    p,w=disk(nr,nt)
    core=rows(h,p)
    t=np.linspace(0.,np.pi,nt+1)
    rim=np.vstack([np.zeros((1,2)),np.c_[np.sin(t),np.cos(t)]])
    check=rows(h,rim)
    bundle=np.vstack([core,check])
    heights=[];cos=[];steps=[];chief=[];data=[]
    for i in range(3):
        Y,info=trace(z,bundle,i,False,epd)
        heights.append(info[106::26].copy());steps.append(info[104]);cos.append(info[105])
        data.append(Y[:len(core),:,0].reshape(len(h),len(p),2))
        chief.append(Y[len(core):,:,0].reshape(len(h),len(rim),2)[:,0])
    Q=np.max(heights,axis=0)[:,None]
    gaps,_,semi=clearance(z,Q,False,buff)
    common=common_gap=None
    try:
        common,_,heights2=common_clearance(z,Q,False,buff)
        common_gap=min(common)
    except ArithmeticError:
        heights2=None
    T=np.asarray(data);K=np.asarray(chief);W=w[None,None,:,None]
    centers=np.sum(T*W,axis=2)
    center=centers.mean(axis=0)
    mono2=np.sum(W*(T-centers[:,:,None,:])**2,axis=(2,3))
    poly2=np.mean(mono2+np.sum((centers-center)**2,axis=2),axis=0)
    chief2=np.sum(W*(T-K[:,:,None,:])**2,axis=(2,3))
    lateral=np.ptp(centers[:,:,1],axis=0)
    ideal=f*np.tan(np.deg2rad(h))
    distortion=np.divide(K[0,:,1]-ideal,ideal,out=np.zeros_like(ideal),where=ideal!=0.)*100.
    # Calculate on the same image plane at all fields, including between training fields.
    return dict(f=f,efl=info[0],epd=epd,epl=info[26],bfl=info[52],sensor=z[18],nr=nr,nt=nt,nh=nh,
                ntrace=len(bundle)*3,angles=h,weights='equal d C F',ids=g,min_forward=min(steps),min_cos=min(cos),
                h_max=Q.ravel(),gaps=gaps,common=common,common_gap=common_gap,
                common_caps=heights2,cap=semi,min_gap=min(gaps),buff=buff,length_mm=sum(thickness(z)),
                mono_um=1000.*np.sqrt(mono2),poly_um=1000.*np.sqrt(poly2),chief_um=1000.*np.sqrt(chief2),
                max_d_um=1000.*np.sqrt(max(mono2[0])),max_poly_um=1000.*np.sqrt(max(poly2)),
                avg_poly_um=1000.*np.sqrt(np.mean(poly2)),max_lateral_um=max(lateral)*1000.,
                max_distortion=max(abs(distortion)),distortion=distortion,lateral_um=lateral*1000.,
                centers_mm=centers[:,:,1],chief_mm=K[:,:,1],ideal_mm=ideal)
def point(y):
    g=np.array(y['ids'])
    z=pack(y['q'],catalog()[0][g])
    if not y['free']:z[18]=parax(z)[1]
    return z,g
def one(file,nr=12,nt=40,nh=21):
    file=Path(file)
    a=read(file)
    root=file.parent/f'quality_{nr}_{nt}_{nh}';guard=Guard(root)
    for i,(name,y) in enumerate(a.items()):
        f=root/(name+'.json')
        if f.exists():
            old=read(f)
            require(old['q']==y['q'] and old['ids']==y['ids'] and old['f']==y['f'],'stale check')
            continue
        z,g=point(y)
        try:
            v=dense(z,g,y['f'],nr,nt,nh)
            v.update(q=y['q'])
            print(name,*[round(v[t],4) if v[t]!=None else None for t in ('max_d_um','max_poly_um','max_lateral_um','min_gap','common_gap','max_distortion')],flush=True)
        except ArithmeticError as ex:
            print(name,str(ex),flush=True)
            v=dict(q=y['q'],ids=y['ids'],f=y['f'],issue=str(ex))
        save(f,v)
        guard.tick(i+1,len(a))
def export(root):
    root=Path(root)
    a={}
    for p in sorted(root.glob('case_*.json')):
        o=read(p)
        for h,v in o['modes'].items():
            g=v.get('full_grid')
            if g:a[f'{p.stem}_{h}']={x:g[x] for x in ['f','free','ids','q','F']}
    for p in sorted(root.glob('trial_*.json')):
        g=read(p).get('full_grid')
        if g:a[p.stem]={x:g[x] for x in ['f','free','ids','q','F']}
    save(root/'candidates.json',a)
def original():
    root=DATA/'DG00';v={}
    for j in range(2):
        x=read(root/f'original_{j}.json')
        v[f'original_{j}']={k:x[k] for k in ['q','ids','f','free','F']}
    save(root/'candidates.json',v)
    one(root/'candidates.json')
if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('file',type=Path,nargs='*')
    p.add_argument('--sizes',type=int,nargs=3,default=(12,40,21))
    a=p.parse_args()
    if not a.file:original()
    for f in a.file:one(f,*a.sizes)

