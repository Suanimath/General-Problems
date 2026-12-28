"""Fixed physical face apertures for a free-standing stop.

The clear radius is chosen before invoking the judge.  No pupil sample or
throughput normalization is changed.  The rim grid is a check on a finite
set, separate from the release's full-pupil verification.
"""
from polish import *
from moments import energy
from precheck import precheck
from shadow import labels
from scipy.optimize import nnls
import csv

# Margins used by the differentiable blank envelope, followed by slightly
# smaller margins assigned to the physical aperture for all 16 optical faces.
profiles={
 'nominal': (1.00135,.00015,.9991),
 'cut': (1.00004,.00040,.9991),
 'steep': (1.00004,.00040,.9998),
 'small': (1.00001,.00012,.99995),
}


def configure(src,profile,engineering=False):
    job,x=prepare(src,.05001 if engineering else .0003,.003 if engineering else .00006)
    job.hold_nominal=True
    job.stop_clearance=.02001 if engineering else .0006
    job.full_stop=False
    job.dlimit=.019991 if engineering else .019998
    a,b,job.cap_limit=profiles[profile]
    job.blank_buffer=(a,b)
    assert job.slot==4 and len(job.extras)>=230
    return job,x


def peak(s,stop,radius,angles=np.arange(121)*.25,az=720,inner=False):
    t=np.arange(az)*(2*np.pi/az)
    pupil=np.vstack(([[0.,0.]],np.column_stack([np.sin(t),np.cos(t)])))
    if inner:
        x=np.polynomial.legendre.leggauss(20)[0]
        t=(np.arange(83)+.29)*2*np.pi/83.
        pupil=np.vstack((pupil,np.column_stack([np.outer(np.sqrt((1+x)/2),np.sin(t)).ravel(),
                                                 np.outer(np.sqrt((1+x)/2),np.cos(t)).ravel()])))
    rim=np.zeros(len(s));travel=np.inf;err=0.
    for f in angles:
        for wi in range(3):
            rt=beam(s,stop,radius,f,wi,pupil,rim)
            travel=min(travel,float(rt[:,6].min()));err=max(err,float(rt[:,7].max()))
    assert len(s)==17 and travel>0 and err<=1e-8
    return np.delete(np.sqrt(rim),stop),dict(angles=len(angles),points=len(pupil),rays=3*len(angles)*len(pupil),
        min_length=travel,stop_aim=err)


def predict(src):
    os.environ['WIDE_DISCRETE']='0'
    original,x=configure(src,'nominal')
    r,g,M=original.evaluate(x,8,10)
    names=labels(original)
    idx=np.flatnonzero(g.v<3e-7)
    keep=np.delete(np.arange(33),np.argmax(abs(x[:16])))
    H=g.j[idx][:,keep];h=(r.v@r.j[:,keep])*.25
    lam,err=nnls(H.T,h)
    assert np.linalg.matrix_rank(H)==len(idx)
    data=dict(src=src,fields=original.fields,loss=loss(r),active=[names[i]for i in idx],
        kkt_error=float(err),gradient_norm=float(np.linalg.norm(h)),multipliers=lam.tolist(),projections={})
    for key in ('cut','steep','small'):
        job,_=configure(src,key)
        rr,u,k=job.evaluate(x,8,10)
        assert abs(loss(rr)-loss(r))<1.e-13
        change=u.v[idx]-g.v[idx]
        delta=np.linalg.lstsq(H,-change,rcond=None)[0]
        q=dict(delta_constraints=change.tolist(),dual_gain=float(lam@change),projected_gain=float(-h@delta),
               step_norm=float(np.linalg.norm(delta)))
        print(src,key,'predicted gain',q['projected_gain'],'dual',q['dual_gain'],'residual',err,flush=True)
        data['projections'][key]=q
    p,maxima=peak(*get(src,False))
    data['aperture_grid']=maxima
    data['ray_height']=p.tolist()
    Path('runs/'+src+'_blank_prediction.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


def assigned(task,x,angles=np.arange(241)*.125,az=720,inner=False):
    args=prescription(x[:33],task.I,4,x[33],x[34],False)
    h,report0=peak(*args,angles=angles,az=az,inner=inner)
    mult,mm=task.blank_buffer
    aperture=h*(1.+.90*(mult-1.))+.85*mm
    data=precheck(args,np.arange(481)*.0625,360,fixed_faces=aperture)
    checks={k:float(v)for k,v in data.items()}
    light=dict(grid=report0,heights=h.tolist(),apertures=aperture.tolist(),min_radial_clearance_mm=float(min(aperture-h)))
    # Compare spherical cap sag, physical thickness and actual air gaps.
    s=np.delete(args[0],args[1],axis=0)
    c=s[:,0]
    mechanical=np.repeat(np.max(aperture.reshape(8,2),axis=1),2)
    light['max_cap']=float(np.max(abs(c)*mechanical))
    assert light['max_cap']<1. and checks['edge']>1. and checks['center']>2. and checks['air']>0.
    assert checks['max_d']<.02 and checks['ttl']<80 and checks['bfd']>12.
    return aperture,light,checks


def fit(src,dst,profile,preset='fit'):
    job,x=configure(src,profile)
    if preset=='moments':
        os.environ['WIDE_DISCRETE']='256';energy(job,256,12,9)
        stages=[(8,10,11),(10,12,15),(12,14,10)]
    else:
        os.environ['WIDE_DISCRETE']='0'
        stages=[(5,6,33),(7,8,34),(8,10,34)]
    E,F=x[33:35]
    for n,m,it in stages:
        x=run(job,x,n,m,it,E-1.e-8,F-1.e-8,0)
    r,g,M=job.evaluate(x,n,m)
    assert g.v.min()>-1.e-6
    radii,detail,checks=assigned(job,x)
    save(dst,x[:33],job.I,4,E,F,fixed_face_radii_mm=radii.tolist(),
         predicted=loss(r),margin=float(g.v.min()),gap=job.gap)
    data=report(dst,256)
    result=dict(key=dst,src=src,preset=preset,profile=profile,range=stages,checks=checks,
          illumination=detail,slack=float(g.v.min()),estimate=data['score'][0],
          T_min=float(np.min(data['absorption_only_transmission'])),T_mean=float(np.mean(data['absorption_only_transmission'])),
          reserve=[job.gap,job.margin,job.stop_clearance,job.dlimit,E,F],flat_support=False,
          blank_buffer=job.blank_buffer,cap_limit=job.cap_limit,score_predicted=loss(r),
          active=[labels(job)[i] for i in np.flatnonzero(g.v<5.e-7)])
    Path('runs/'+dst+'_envelope.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print('apertures',dst,result['estimate'],result['T_min'],detail['max_cap'],detail['min_radial_clearance_mm'],flush=True)


def verify(key):
    from audit import fixed
    f=Path('models/'+key+'.optiland.json')
    d=json.loads(Path('models/'+key+'.report.json').read_bytes())
    args=fixed(d)
    h,t=peak(*args,angles=np.arange(481)*.0625,az=1440,inner=True)
    p=np.delete([r['clear_radius_mm'] for r in d['prescription']['surfaces']],args[1])
    mm=p-h
    assert np.min(mm)>0 and d['eligible']
    t.update(submission_sha256=__import__('hashlib').sha256(f.read_bytes()).hexdigest(),
             clearances=mm.tolist(),minimum_mm=float(np.min(mm)))
    Path('runs/'+key+'_fixed_rim.json').write_text(json.dumps(t,indent=2,allow_nan=False)+'\n')
    print(key,t['rays'],t['minimum_mm'])


if __name__=='__main__':
    for a in sys.argv[2:]:
        if sys.argv[1]=='predict':predict(a)
        elif sys.argv[1]=='verify':verify(a)
        else:fit(*a.split(':'))

