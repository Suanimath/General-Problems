"""Serialize a real circular mark on a spherical interface of an existing lens.

No extra optical surface, tangential field mask, material change or aperture
underfill is introduced. The surface is the physical stop. All 16 aperture
radii are assigned before the official evaluation and checked independently.
"""
from verify import *
from optical import prescription,beam,para
import distortion
def rimcheck(s,j,R,N=241,az=720,inner=False):
    assert (len(s)==16 or (len(s) in (14,15) and j==5 and s[4,3]!=1. and s[5,3]!=1.
            and (len(s)==15 or (s[11,3]!=1. and s[12,3]!=1.))))
    t=np.arange(az)*2.*np.pi/az
    P=np.vstack(([[0.,0.]],np.column_stack((np.sin(t),np.cos(t)))))
    if inner:
        u=np.polynomial.legendre.leggauss(20)[0]
        az0=2.*np.pi*(np.arange(83)+.29)/83.
        P=np.vstack((P,np.column_stack([np.outer(np.sqrt((u+1.)/2.),np.sin(az0)).ravel(),
                                       np.outer(np.sqrt((u+1.)/2.),np.cos(az0)).ravel()])))
    rim=np.zeros(len(s));travel=np.inf;error=0.
    for f in np.linspace(0.,30.,N):
        for w in range(3):
            data=beam(s,j,R,f,w,P,rim)
            travel=min(travel,float(data[:,6].min()))
            error=max(error,float(data[:,7].max()))
    outer=np.sqrt(rim)
    # At large incidence a partial radial fold can make the interior pupil
    # set the downstream aperture. Refine it, then widen each affected face.
    radial=np.linspace(.88,1.,85 if not inner else 130)
    angle=np.linspace(-.36,.36,71 if not inner else 109)
    v=np.linspace(-1.,1.,2401 if not inner else 5381)
    D=np.vstack((np.column_stack((np.zeros(len(v)),v)),
        np.column_stack([np.outer(radial,np.sin(angle)).ravel(),np.outer(radial,np.cos(angle)).ravel()])))
    fields=([30.,29.9375,29.75,29.5,29.,28.] if not inner else list(np.linspace(28.,30.,19)))
    for f in fields:
        for w in range(3):
            data=beam(s,j,R,f,w,D,rim)
            travel=min(travel,float(data[:,6].min()))
            error=max(error,float(data[:,7].max()))
    h=np.sqrt(rim)
    assert abs(h[j]-R)<1.e-8 and travel>1.e-8 and error<1.e-8
    return h,dict(points=len(P),angles=N,rays=3*(N*len(P)+len(fields)*len(D)),min_length=travel,
                  stop_aim=error,stop=j,stop_radius=R,extra_over_outer=(h-outer).tolist())

def analyze(s,j,R,ap):
    r=np.repeat(ap.reshape(8,2).max(1),2)
    c=s[:,0];thick=s[:,1]
    cap=np.max(abs(c)*r)
    assert cap<1.
    def sag(k,h):return k*h*h/(1.+np.sqrt(1.-(k*h)**2))
    z=np.r_[0.,np.cumsum(thick)]
    gaps=[]
    for a in range(15):
        for b in range(a+1,16):
            h=min(r[a],r[b])
            lo=min(z[b]-z[a],z[b]-z[a]+sag(c[b],h)-sag(c[a],h))
            gaps.append((a,b,lo))
    edge=min(z[i+1]-z[i]+sag(c[i+1],r[i])-sag(c[i],r[i])for i in range(0,16,2))
    E,m,_=para(s,j)
    numbers=dict(cap=cap,center=min(thick[::2]),edge=edge,bfd=thick[-1],ttl=sum(thick),
                 min_separation=min(q[2]for q in gaps),F=E*m/(2.*R),E=E)
    return {k:float(v)for k,v in numbers.items()}

def emit(key):
    p=json.load(open('models/'+key+'.json'))
    slot=p['slot'];j=slot-8
    assert slot>=8
    a=physical(*load(key),slot,p['efl'],p['fno'])
    assert np.max(abs(a-np.array(p['physical'])))<1.e-10
    radii=p['interface_clear_radii_mm']
    assert len(radii)==16 and min(radii)>0. and abs(radii[j]-a[32])<1.e-11
    lens=Optic(name='Spherical stop eight element lens '+key)
    lens.surfaces.add(index=0,thickness=float('inf'))
    for i in range(16):
        cat,name=p['ids'][i//2].split(':',1)
        mat='air'if i%2 else catalog_material(dict(name=name,catalog=cat))
        lens.surfaces.add(index=i+1,radius=float('inf') if a[i]==0 else 1./a[i],thickness=a[i+16],material=mat,
            is_stop=(i==j),aperture=RadialAperture(r_max=radii[i]))
    lens.surfaces.add(index=17,thickness=0.)
    lens.set_aperture(aperture_type='float_by_stop_size',value=2.*a[32])
    lens.fields.set_type('angle')
    for t in (0,10,20,30):lens.fields.add(y=t,x=0.,vx=0.,vy=0.,weight=.25)
    for w in WAVELENGTHS_UM:lens.wavelengths.add(value=w,is_primary=w==.5875618,weight=1./3)
    file='models/'+key+'.optiland.json'
    save_optiland_file(lens,file)
    data=json.load(open(file))
    from examples.make_optiland_exports import _relative_glass_paths
    _relative_glass_paths(data)
    json.dump(data,open(file,'w'),indent=2)
    return data

def prep(src,dst,write=True):
    assert dst.startswith('x4')
    cfg=json.load(open('models/'+src+'.json'))
    z,I=load(src);slot=cfg['slot'];E,F=cfg['efl'],cfg['fno']
    s,j,R=prescription(z,I,slot,E,F,False)
    h,scan=rimcheck(s,j,R)
    factor=json.load(open('runs/'+src+'_wave.json')).get('safety',1.) if Path('runs/'+src+'_wave.json').exists()else 1.
    radius=h*(1.+factor*.90e-5)+factor*.102e-3
    radius[np.array(scan["extra_over_outer"])>1.e-6]+=.00083
    radius[j]=R
    check=analyze(s,j,R,radius)
    dd=distortion.check(src) if not Path('runs/'+src+'_distortion.json').exists() else json.load(open('runs/'+src+'_distortion.json'))
    note=dict(key=dst,source=src,stop_face=j,slot=slot,scan=scan,checks=check,face_peaks=h.tolist(),clear_radii=radius.tolist(),
              distortion=dd,stop_mark='Opaque concentric annulus outside the circular clear radius on this optical interface')
    print(src,'check',check,'distortion',dd['max_absolute_distortion_pct'],flush=True)
    Path('runs/'+dst+'_face.json').write_text(json.dumps(note,indent=1)+'\n')
    if not write:return note
    assert check['edge']>1. and check['center']>2. and check['min_separation']>1.e-7
    assert check['ttl']<80. and check['bfd']>12. and dd['max_absolute_distortion_pct']<2.
    save(dst,z,I,slot,E,F,interface_clear_radii_mm=radius.tolist(),gap=cfg['gap'],margin=cfg['margin'],predicted=cfg['predicted'])
    return note

def validate(src,dst):
    assert not any(Path('models/'+dst+tag).exists()for tag in ('.json','.optiland.json','.report.json'))
    prep(src,dst,True)
    data=emit(dst)
    tick=time.monotonic()
    report=evaluate_design(data,challenge='wide_angle')
    json.dump(report,open('models/'+dst+'.report.json','w'),indent=2)
    print(dst,report['status'],report['score'],report['official'],round(time.monotonic()-tick,2),str(report['violations'])[:540],flush=True)
    assert report['official'] and report['eligible']
if __name__=='__main__':
    if sys.argv[1]=='test':
        for src in sys.argv[2:]:
            try:prep(src,src+'test',False)
            except (AssertionError,ArithmeticError,ValueError)as e:print('bad',src,str(e)[:88],flush=True)
    else:validate(*sys.argv[1:])

