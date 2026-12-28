"""Paired, deterministic small-perturbation test on physical glass surfaces.

The chosen box is an illustrative stress test. No commercial tolerances,
probability of acceptance or new contest score are inferred. Mechanical
and aperture checks use the real nominal blanks, with no post-perturbation
resizing, re-aiming of the assembly, refocus, stop masking, or redesign.
"""
from x4glue import analyze
from audit import fixed
from optical import *
from scipy.stats import qmc
import csv,hashlib

def pupil(n=6):
    u,w=np.polynomial.legendre.leggauss(n)
    a=np.arange(4*n)*np.pi/(2*n)
    points=np.vstack([np.array([[0.,0.]]),np.column_stack((np.sin(a),np.cos(a))),
      np.column_stack((np.outer(np.sqrt((1.+u)/2.),np.sin(a)).ravel(),
                       np.outer(np.sqrt((1.+u)/2.),np.cos(a)).ravel()))])
    weights=np.repeat(w,4*n)/(2.*4*n*3)
    return points,weights

def sample(s,j,R,radii,P,W):
    t=analyze(s,j,R,radii);E=t['E']
    mech=t['center']>=2. and t['edge']>=1. and t['min_separation']>0. and t['cap']<1.
    lengths=t['bfd']>=12. and t['ttl']<=80.
    spec=23.52<=E<=24.48 and 3.8<=t['F']<=4.2
    h=np.zeros(len(s));peak=0.;rr=0.;minT=1.;minL=np.inf;aim=0.
    fields=(0.,10.,20.,30.)
    # Intermediate field rays cover central, half-radius and outer rings.
    rings=np.vstack([P[:25],P[1:25]*.5])
    for f in range(31):
        X=P if f in fields else rings
        p=np.array([beam(s,j,R,f,w,X,h)for w in range(3)])
        minL=min(minL,np.min(p[:,:,6]))
        aim=max(aim,np.max(p[:,:,7]))
        if f in fields:
            q=p[:,-len(W):,:2];center=(q*W[None,:,None]).sum(axis=(0,1))
            rr=max(rr,np.sqrt((((q-center)**2).sum(2)*W).sum())*1000.)
            minT=min(minT,min(((p[:,-len(W):,5]**2)*W).sum(axis=1)*3.))
    for f in np.arange(.25,30.01,.25):
        y=beam(s,j,R,f,1,P[:1])[0,1]
        peak=max(peak,abs(y/(E*np.tan(np.deg2rad(f)))-1.))
    clear=float(min(np.delete(radii-np.sqrt(h),j)))
    optics=clear>0. and aim<1.e-8 and minL>0.
    return dict(E=float(E),F=float(t['F']),center=t['center'],edge=t['edge'],cap=t['cap'],
        min_separation_um=1000*t['min_separation'],bfd=float(t['bfd']),ttl=t['ttl'],
        clearance_um=1000*clear,max_distortion_pct=float(peak*100.),max_RMS_um=float(rr),min_T=float(minT),
        mechanical=bool(mech),length=bool(lengths),nominal=bool(spec),pupil=bool(optics),distortion=bool(peak<=.02),
        passes=bool(mech and lengths and spec and optics and peak<=.02))

def run(keys,power=6,seed=27391,suffix='sensitivity'):
    # Scramble and then reflect every direction for a paired comparison.
    v=qmc.Sobol(d=31,scramble=True,seed=seed).random_base2(power)
    delta=np.vstack([2*v-1,1-2*v])
    P,W=pupil()
    labels=['mechanical','length','nominal','pupil','distortion','passes']
    ranges=['clearance_um','max_distortion_pct','max_RMS_um','min_T']
    for key in keys:
        assert key.startswith('x4')
        if suffix=='preview':
            from x4glue import actual
            s,j,R=actual(key)
            radii=np.array(json.load(open('runs/'+key+'test_face.json'))['clear_radii'])
            digest=hashlib.sha256(Path('models/'+key+'.json').read_bytes()).hexdigest()
        else:
            report=json.load(open('models/'+key+'.report.json'))
            assert report['eligible']and report['official']
            s,j,R=fixed(report)
            radii=np.array([q['clear_radius_mm']for q in report['prescription']['surfaces']])
            digest=hashlib.sha256(Path('models/'+key+'.optiland.json').read_bytes()).hexdigest()
            assert digest==json.load(open('runs/'+key+'_audit.json'))['sha256']
        assert len(s)==15 and j==5
        nominal=sample(s,j,R,radii,P,W);assert nominal['passes']
        rows=[];tick=time.monotonic()
        for rank,u in enumerate(delta):
            a=s.copy();r=radii.copy()
            a[:,0]*=(1.+1.e-4*u[:15])
            a[:,1]+=.002*u[15:30]
            r[j]=R+.0005*u[30]
            row=sample(a,j,r[j],r,P,W)
            rows.append(dict(row=rank,**row))
        counts={k:int(sum(q[k]for q in rows))for k in labels}
        stats={k:np.percentile([q[k]for q in rows],[0,10,50,90,100]).tolist()for k in ranges}
        data=dict(key=key,sha256=digest,case=suffix,seed=seed,sobol_power=power,mirrored=True,number=len(delta),
          dimensions=31,half_width=dict(curvature_relative=.0001,axial_step_mm=.002,stop_radius_mm=.0005),
          objective='paired diagnostic, fixed clear radii, no redesign, no yield model, no contest regrading',
          fields_4=[0,10,20,30],rms_nodes=len(W),aperture_fields=31,distortion_step_deg=.25,
          baseline=nominal,counts=counts,quantiles_pct=[0,10,50,90,100],stats=stats,elapsed=time.monotonic()-tick)
        Path('runs/'+key+'_'+suffix+'.json').write_text(json.dumps(data,indent=1)+'\n')
        with open('runs/'+key+'_'+suffix+'.csv','w',newline='')as f:
            out=csv.DictWriter(f,fieldnames=list(rows[0]))
            out.writeheader();out.writerows(rows)
        print(key,counts,stats['clearance_um'],round(data['elapsed'],2),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='validation':run(sys.argv[2:],8,22037,'holdout')
    elif sys.argv[1]=='external':run(sys.argv[2:],10,73531,'replicate')
    elif sys.argv[1]=='preview':run(sys.argv[2:],suffix='preview')
    else:run(sys.argv[1:])

