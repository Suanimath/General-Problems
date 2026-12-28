"""Validate and export the single physical interface of cemented elements 3/4."""
from x4contact import joint
from x4face import *
from types import FunctionType
from examples.make_optiland_exports import _relative_glass_paths
import x4rms,x4fresnel

def actual(key,atten=True):
    cfg=json.load(open('models/'+key+'.json'))
    assert cfg['joint'] and cfg['contact_after_element']==3 and cfg['slot']==13
    z,I=load(key)
    assert z[5]==z[6] and z[21]==0.
    rear=cfg.get('contacts')==[3,7]
    if rear:
        from s4_rear import physical2
        assert z[13]==z[14] and z[29]==0.
        s,j,R=physical2(np.r_[z,cfg['efl'],cfg['fno']],I)
    else:s,j,R=joint(np.r_[z,cfg['efl'],cfg['fno']],I)
    if not atten:s[:,5:]=0.
    assert len(s)==(14 if rear else 15) and j==5 and np.count_nonzero(s[:,3]!=1.)==8
    return s,j,R

def using_actual(f,*args):
    return FunctionType(f.__code__,dict(f.__globals__,get=actual),f.__name__,f.__defaults__)(*args)

def analyze(s,j,R,radii):
    assert len(s)==len(radii) and len(s) in (14,15) and j==5 and abs(radii[j]-R)<1.e-10
    glass=np.flatnonzero(s[:,3]!=1.)
    rear=len(s)==14
    assert glass.tolist()==[0,2,4,5,7,9,11,12 if rear else 13]
    r=radii.copy()
    for i in [0,2,7,9]:r[i:i+2]=max(r[i:i+2])
    if rear:r[11:14]=max(r[11:14])
    else:
        for i in [11,13]:r[i:i+2]=max(r[i:i+2])
    r[4:7]=max(r[4:7])
    c=s[:,0];h=s[:,1]
    cap=max(abs(c)*r)
    assert cap<1.
    def sag(c,r):return c*r*r/(1.+np.sqrt(1.-(c*r)**2))
    z=np.r_[0.,np.cumsum(h)]
    edge_min=min(h[i]+sag(c[i+1],r[i])-sag(c[i],r[i]) for i in glass)
    sep=np.inf
    for p in range(len(s)-1):
        for q in range(p+1,len(s)):
            b=min(r[p],r[q])
            sep=min(sep,z[q]-z[p],z[q]-z[p]+sag(c[q],b)-sag(c[p],b))
    E,a,_=para(s,j)
    return dict(cap=float(cap),center=float(min(h[glass])),edge=float(edge_min),bfd=h[-1],ttl=float(h.sum()),
        min_separation=float(sep),F=E*a/(2.*R),E=E,annulus_width=float(r[5]-R),joint_radius=float(r[5]))

def build(dst):
    cfg=json.load(open('models/'+dst+'.json'))
    s,j,R=actual(dst)
    optic=Optic(name='Eight element objective with a shared stop face '+dst)
    optic.surfaces.add(index=0,thickness=float('inf'))
    count=0
    for k,row in enumerate(s):
        mat='air'
        if row[3]!=1.:
            cat,name=cfg['ids'][count].split(':',1)
            mat=catalog_material(dict(catalog=cat,name=name));count+=1
        optic.surfaces.add(index=k+1,radius=float('inf')if row[0]==0 else 1./row[0],
            thickness=row[1],material=mat,is_stop=(k==j),
            aperture=RadialAperture(r_max=cfg['interface_clear_radii_mm'][k]))
    assert count==8
    optic.surfaces.add(index=len(s)+1,thickness=0.)
    optic.set_aperture(aperture_type='float_by_stop_size',value=2.*R)
    optic.fields.set_type('angle')
    for ang in (0,10,20,30):optic.fields.add(y=ang,x=0.,vx=0.,vy=0.,weight=.25)
    for w in WAVELENGTHS_UM:optic.wavelengths.add(value=w,is_primary=w==.5875618,weight=1./3)
    fn='models/'+dst+'.optiland.json'
    save_optiland_file(optic,fn)
    data=json.load(open(fn));_relative_glass_paths(data)
    json.dump(data,open(fn,'w'),indent=2)
    return data

def prep(src,dst,write=True):
    assert src.startswith(('x4','s4')) and dst.startswith(('x4','s4'))
    assert not any(Path('models/'+dst+k).exists()for k in('.json','.report.json','.optiland.json'))
    s,j,R=actual(src)
    cfg=json.load(open('models/'+src+'.json'))
    z,I=load(src)
    h,scan=rimcheck(s,j,R)
    magnify=cfg['gap']/.0003
    ap=h*(1.+magnify*.9e-5)+magnify*.102e-3
    ap[np.array(scan['extra_over_outer'])>1.e-6]+=.00083
    ap[j]=R
    chk=analyze(s,j,R,ap)
    path=Path('runs/'+src+'_distortion.json')
    dd=json.loads(path.read_text())if path.exists()else using_actual(distortion.check,src)
    rms=using_actual(x4rms.quality,src)
    note=dict(source=src,key=dst,stop_face=j,slot=13,scan=scan,checks=chk,face_peaks=h.tolist(),clear_radii=ap.tolist(),
       distortion=dd,stop_mark='Circular physical aperture on the shared glass/glass face of elements 3 and 4')
    Path('runs/'+dst+'_face.json').write_text(json.dumps(note,indent=1)+'\n')
    print(src,'checks',chk,'max_distortion',dd['max_absolute_distortion_pct'],'rms_rel',rms['peak_relative'],flush=True)
    if not write:return
    assert chk['edge']>1. and chk['center']>2. and chk['min_separation']>1.e-7
    assert chk['ttl']<80. and chk['bfd']>12. and dd['max_absolute_distortion_pct']<2.
    assert rms['peak_relative']<.001
    save(dst,z,I,13,cfg['efl'],cfg['fno'],joint=True,contact_after_element=3,interface_clear_radii_mm=ap.tolist(),
        gap=cfg['gap'],margin=cfg['margin'],predicted=cfg['predicted'],contacts=cfg.get('contacts',[3]))

def validate(src,dst):
    prep(src,dst)
    data=build(dst)
    tick=time.monotonic()
    report=evaluate_design(data,challenge='wide_angle')
    json.dump(report,open('models/'+dst+'.report.json','w'),indent=2)
    print(dst,report['status'],report['score'],report['official'],round(time.monotonic()-tick,2),str(report['violations'])[:640],flush=True)
    assert report['official']and report['eligible']

if __name__=='__main__':
    if sys.argv[1]=='test':
        for src in sys.argv[2:]:prep(src,src+'test',False)
    elif sys.argv[1]=='flux':
        for src in sys.argv[2:]:using_actual(x4fresnel.report,src)
    else:validate(*sys.argv[1:])

