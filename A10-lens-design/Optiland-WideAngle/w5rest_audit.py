"""Independent real-ray checks and native v2.1.0 serialization for wide designs.

All scores here are diagnostics until the external CLI returns an official,
eligible report. No optimization feedback. The 512 result is always separate.
"""
from pathlib import Path
from time import monotonic,process_time
from collections import Counter
from scipy.optimize import minimize_scalar
import hashlib,runpy,subprocess,sys,os,tempfile,json
import numpy as np
from w5rest_chart import ROOT,Anchor,read,put,NAMES,N,INDEX
from w5rest_trace import Kernel,physical_config
from optical import para

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def record(c):
    x=np.array(c['x']);I=np.array([INDEX[q]for q in c['ids']])
    assert x.shape==(35,) and I.shape==(8,)
    return physical_config(x,I,c['contacts'])

def controls(s,j,R,h):
    c=s[:,0];d=s[:,1]
    radii=h.copy()
    radii[j]=R
    r=radii.copy()
    glass=np.flatnonzero(s[:,3]!=1.)
    assert len(glass)==8 and glass[2:4].tolist()==[4,5]
    # A cemented chain shares one mechanical blank radius. Each individual
    # clear aperture is still just the measured whole-field footprint + reserve.
    for seq in np.split(glass,1+np.flatnonzero(np.diff(glass)!=1)):
        sl=slice(seq[0],seq[-1]+2)
        r[sl]=r[sl].max()
    cap=float(np.max(abs(c)*r))
    if cap>=1.:raise ArithmeticError('sphere cap',cap)
    def sag(x,y):return x*y*y/(1.+np.sqrt(1.-x*x*y*y))
    edge=d[glass]+sag(c[glass+1],r[glass])-sag(c[glass],r[glass])
    z=np.r_[0.,np.cumsum(d)]
    i,k=np.triu_indices(len(s),1)
    u=np.minimum(r[i],r[k])
    sep=np.minimum(z[k]-z[i],z[k]-z[i]+sag(c[k],u)-sag(c[i],u))
    E,a,_=para(s,j)
    g=dict(cap=cap,edge=float(edge.min()),center=float(d[glass].min()),separation=float(sep.min()),
           total=float(sum(d)),bfd=float(d[-1]),efl=float(E),fno=float(a*E/(2.*R)),
           stop_annulus_mm=float(r[j]-R))
    return g,r

def distortion(args,K,step):
    s,j,R=args
    E=para(s,j)[0]
    ray=np.zeros((1,2))
    def delta(t):
        if t==0.:return 0.
        y=K.beam(s,j,R,t,1,ray)[0,1]
        return y/(E*np.tan(np.deg2rad(t)))-1.
    T=np.linspace(0,30,round(30./step)+1)
    d=np.array([delta(t) for t in T])
    centers=[(float(T[np.argmax(abs(d))]),float(np.max(abs(d))))]
    where=np.flatnonzero(np.diff(d)[1:]*np.diff(d)[:-1]<=0.)+1
    for i in where:
        p=minimize_scalar(lambda t:-np.sign(d[i])*delta(t),bounds=(T[i-1],T[i+1]),method='bounded',options={'xatol':1.e-11})
        centers.append((float(p.x),float(abs(delta(p.x)))))
    angle,value=max(centers,key=lambda x:x[1])
    return dict(step=step,peak_deg=angle,max_abs=value,extrema=centers)

def scan(args,K,dense):
    s,j,R=args
    z=np.zeros(len(s));mintravel=np.inf;aim=0.
    # Nominal and half-spoke angular offsets sample opposed meridional and
    # sagittal rays. An extra radial fan resolves folds near the 30° edge.
    N,az=(481,1440) if dense else (121,360)
    angle=np.arange(az)*2.*np.pi/az
    P=np.vstack(([0.,0.],np.column_stack((np.sin(angle),np.cos(angle)))))
    if dense:
        u=np.polynomial.legendre.leggauss(20)[0]
        phi=(np.arange(83)+.29)*2.*np.pi/83
        Q=(np.outer(np.sqrt((1.+u)/2.),np.exp(1j*phi))).ravel()
        P=np.vstack([P,np.column_stack([Q.real,Q.imag])])
    radial=np.linspace(.88,1.,130 if dense else 51)
    phi=np.linspace(-.36,.36,109 if dense else 45)
    q=np.outer(radial,np.exp(1j*phi)).ravel()
    stations=np.linspace(-1.,1.,5381 if dense else 1001)
    D=np.vstack((np.column_stack([q.imag,q.real]),np.column_stack([np.zeros(len(stations)),stations])))
    outer=None
    for rays,fields in [(P,np.linspace(0.,30.,N)),(D,np.linspace(28.,30.,19 if dense else 5))]:
        for f in fields:
            for wave in range(3):
                y=K.beam(s,j,R,f,wave,rays,z)
                mintravel=min(mintravel,float(y[:,6].min()))
                aim=max(aim,float(y[:,7].max()))
        if outer is None:outer=np.sqrt(z)
    h=np.sqrt(z)
    assert abs(h[j]-R)<1.e-8
    ap=h*(1.+9.e-6)+.000102;ap[h-outer>1.e-6]+=.00083;ap[j]=R
    return ap,dict(angles=N,points=len(P),peak=h.tolist(),minlen=mintravel,aim=aim,interior_peak_mm=float(max(h-outer)))

def rms(args,K,rings=(16,32)):
    s,j,R=args
    rows=[]
    for nr in rings:
        u,w=np.polynomial.legendre.leggauss(nr)
        A=np.outer(np.sqrt((1.+u)/2.),np.exp(2j*np.pi*np.arange(4*nr)/(4*nr))).ravel()
        P=np.column_stack([A.real,A.imag])
        weights=np.repeat(w/(24.*nr),4*nr)
        row=[]
        for f in (0.,10.,20.,30.):
            xy=np.array([K.beam(s,j,R,f,i,P)[:,:2] for i in range(3)])
            center=(xy*weights[None,:,None]).sum((0,1))
            row.append(float(np.sqrt(np.sum((xy-center)**2*weights[None,:,None]))))
        rows.append(row)
    return dict(rings=rings,field_mm=rows,peak_relative=float(np.max(abs(np.diff(rows,axis=0))/np.asarray(rows)[1:])))

def endpoint(item,dense=False):
    t=process_time();start=monotonic()
    K=Kernel();args=record(item)
    r=dict(dense=bool(dense),screen=False)
    try:
        ap,scan0=scan(args,K,dense)
        r.update(radii=ap.tolist(),scan=scan0)
        cfg,mechanic=controls(*args,ap);r['constraints']=cfg
        r['distortion']=distortion(args,K,.001 if dense else .025)
        r['rms']=rms(args,K,(16,32,64) if dense else (16,32))
        good=(cfg['cap']<1. and cfg['center']>=2. and cfg['edge']>=1. and cfg['separation']>1.e-7 and
              cfg['total']<=80. and cfg['bfd']>=12. and 23.52<=cfg['efl']<=24.48 and 3.8<=cfg['fno']<=4.2 and
              scan0['minlen']>1.e-7 and scan0['aim']<1.e-8 and r['distortion']['max_abs']<=.02 and r['rms']['peak_relative']<=1.e-3)
        r['screen']=bool(good)
        for disk in ((256,512) if dense else (256,)):
            metric=K.mtf(args,disk)
            r[str(disk)]=metric
            r['Tmin'+str(disk)]=float(np.min(metric['absorption_only_transmission']))
    except (ArithmeticError,ValueError) as e:
        r['error']=str(e);r['screen']=False
    r.update(cpu=process_time()-t,elapsed=monotonic()-start,ray_counts=K.drain())
    return r

def export(item,ap,folder):
    from optiland.optic import Optic
    from optiland.physical_apertures import RadialAperture
    from optiland.fileio import save_optiland_file
    from examples.make_optiland_exports import _relative_glass_paths
    from prescription import catalog_material,WAVELENGTHS_UM
    s,j,R=record(item)
    assert len(ap)==len(s)
    lens=Optic(name='Wide-angle objective '+folder.name)
    lens.surfaces.add(index=0,thickness=float('inf'))
    q=0
    for i,row in enumerate(s):
        material='air'
        if row[3]!=1.:
            cat,name=item['ids'][q].split(':',1)
            material=catalog_material(dict(name=name,catalog=cat));q+=1
        lens.surfaces.add(index=i+1,radius=1./row[0] if row[0] else float('inf'),thickness=row[1],
                          material=material,is_stop=i==j,aperture=RadialAperture(r_max=ap[i]))
    assert q==8
    lens.surfaces.add(index=len(s)+1,thickness=0.)
    lens.set_aperture(aperture_type='float_by_stop_size',value=2.*R)
    lens.fields.set_type('angle')
    for t in (0.,10.,20.,30.):lens.fields.add(x=0.,y=t,vx=0.,vy=0.,weight=.25)
    for w in WAVELENGTHS_UM:lens.wavelengths.add(value=w,is_primary=w==.5875618,weight=1./3)
    p=folder/'lens.optiland.json'
    save_optiland_file(lens,str(p))
    obj=read(p);_relative_glass_paths(obj);put(p,obj)
    return p

def official(item,d,folder):
    cli=(Path(os.environ['RELEASE'])/'challenge_evaluator.py').resolve()
    rev=subprocess.check_output(['git','-C',str(cli.parent),'rev-parse','HEAD'],text=True).strip()
    assert rev=='7edc3fcfa29b8baab002d2a647a8ab275b66bb17'
    assert not subprocess.check_output(['git','-C',str(cli.parent),'status','--porcelain','--untracked-files=no'])
    p=export(item,d['radii'],folder);out=folder/'report.json'
    t=monotonic();c0=os.times()
    with tempfile.TemporaryDirectory(dir=folder.resolve()) as tmp:
        run=subprocess.run([sys.executable,str(cli),str(p.resolve()),'--challenge','wide_angle','--output',str(out.resolve())],
                           cwd=tmp,capture_output=True,text=True)
    c1=os.times()
    (folder/'cli.log').write_text(run.stdout+run.stderr)
    r=read(out)
    meta=dict(commit=rev,cli_sha=sha(cli),lens_sha=sha(p),report_sha=sha(out),official=r['official'],eligible=r['eligible'],
              elapsed=monotonic()-t,cpu=(c1.children_user+c1.children_system-c0.children_user-c0.children_system),
              score=r.get('score'),violations=r['violations'])
    if r['official'] and r['eligible']:
        compare=runpy.run_path('../Optiland-Results/verify.py')['compare']
        score,n,h=compare('wide_angle',p.read_bytes(),out.read_bytes())
        assert run.returncode==0 and abs(score-d['256']['score'][0])<5.e-10
        meta['independent_delta']=float(d['256']['score'][0]-score)
        meta['Tmin']=d['Tmin256']
    return meta

def run(tag,keys='*',mode='screen'):
    assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
    root=ROOT/tag;assert root.is_dir() and mode in ('screen','dense','grade','full')
    for p in sorted(root.glob('*.json')):
        if p.stem=='plan' or keys!='*' and p.stem not in keys.split(','):continue
        r=read(p);item=r['selected']
        if item is None:continue
        folder=root/'accept'/p.stem;folder.mkdir(parents=True,exist_ok=True)
        path=folder/('dense.json' if mode in ('dense','full') else 'screen.json')
        if path.exists():
            d=read(path);assert d['source_sha']==sha(p)
        else:
            d=endpoint(item,mode in ('dense','full'));d['source_sha']=sha(p);put(path,d)
        off=folder/'official.json';official_record={}
        if mode in ('grade','full') and d['screen'] and not r['over_cap']:
            if off.exists():
                official_record=read(off)
                assert official_record['lens_sha']==sha(folder/'lens.optiland.json') and official_record['report_sha']==sha(folder/'report.json')
                if mode=='full':
                    # Never reuse a native file with differing physical radii.
                    old=read(folder/'screen.json') if (folder/'screen.json').exists() else d
                    if old['radii']!=d['radii']:raise ValueError('grade dense as a new endpoint')
            else:
                official_record=official(item,d,folder);put(off,official_record)
        print(p.stem,d['screen'],d.get('256',{}).get('score'),d.get('512',{}).get('score'),
              d.get('Tmin256'),official_record.get('score'),d['cpu'],flush=True)
if __name__=='__main__':run(*sys.argv[1:])
