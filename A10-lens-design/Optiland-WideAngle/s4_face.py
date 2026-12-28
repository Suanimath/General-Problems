"""Verify the winning physical aperture and geometry after a genuine glass
exchange on the third rear surface. Includes a meridional fold search and
separate RMS convergence and reverse-ray checks.
"""
from s4_real import *
from x4safe import proof
import x4face,distortion,x4rms
from scipy.optimize import nnls
def polish(src,name,cosine='0.1001',floor='.30',safety='1',mode='normal'):
    assert name.startswith('s4')
    tick=time.monotonic()
    file=Path('runs/'+src+'.json')
    p=json.loads((file if file.exists()else Path('models/'+src+'.json')).read_bytes())
    I=np.array([names.index(t)for t in p['ids']])
    k=float(safety)
    E=23.52+.00001*k;F=3.8+.000002*k
    os.environ['S4_ARC']=str(cosine);os.environ['S4_FLOOR']=str(floor)
    job,y=setup_real(p.get('source',src),np.array(p['z']),I,.125,k,(E,F))
    assert job.slot==13
    job.dlimit=.019997
    y[31]=0.
    stages=[]
    phases=[(6,7,23,256),(8,9,21,256),(10,12,16,256)]
    if mode=='fast':phases=[(6,7,22,256),(8,9,14,256)]
    if mode=='high':phases=[(8,10,28,256),(10,12,23,256),(13,16,18,256)]
    for n,m,it,disk in phases:
        y=solve(job,y,n,m,it,disk,marker=stages,lm=1.e-6)
    r,g,mt=state(job,y,n,m,256)
    ct=proof(job,y)
    free=np.delete(np.arange(33),[31,job.zero])
    grad=r.j[:,free].T@r.v*.25
    ix=np.flatnonzero(g.v<1.e-7)
    mu,err=nnls(g.j[ix][:,free].T,grad)
    tags=labels(job)+[f'T_{i}'for i in range(12)]+[f'cos2_{i}'for i in range(3)]
    contact=[dict(label=tags[i],slack=g.v[i],price=h)for i,h in zip(ix,mu)]
    print('KKT',name,val(r),min(g.v),err,'ct',ct,'throughput',min(job.T.v),flush=True)
    s,j,R=prescription(y[:33],I,13,E,F)
    h,scan=x4face.rimcheck(s,j,R)
    rad=h*(1.+k*.90e-5)+k*.102e-3
    rad[np.array(scan["extra_over_outer"])>1.e-6]+=.00083
    rad[j]=R
    check=x4face.analyze(s,j,R,rad)
    print('check',check,flush=True)
    assert check['edge']>1. and check['center']>2. and check['min_separation']>1.e-7
    assert check['ttl']<80. and check['bfd']>12.
    save(name,y[:33],I,13,E,F,interface_clear_radii_mm=rad.tolist(),gap=job.gap,margin=min(g.v),predicted=val(r))
    dd=distortion.check(name)
    assert dd['max_absolute_distortion_pct']<2.
    rms=x4rms.quality(name)
    rec=dict(key=name,source=src,cosine=float(cosine),floor=float(floor),safety=k,slot=job.slot,contacts=contact,
        KKT_norm=float(err),min_slack=float(min(g.v)),complementarity=float(max(abs(mu*g.v[ix]))),steps=stages,proxy=val(r),
        transmitted_cosines=ct,scan=scan,face_peaks=h.tolist(),clear_radii=rad.tolist(),checks=check,
        distortion=dd,quadrature=rms,seconds=time.monotonic()-tick)
    Path('runs/'+name+'_face.json').write_text(json.dumps(rec,indent=1,allow_nan=False)+'\n')
    x4face.emit(name)
    print('ready',name,rms['predicted'],rms['peak_relative'],rms['T_min'],rec['seconds'],flush=True)
if __name__=='__main__':polish(*sys.argv[1:])

