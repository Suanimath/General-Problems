"""Independent NumPy forward check of the fixed RESTORE 50 mm task."""
import json,sys
from pathlib import Path
from functools import lru_cache
import numpy as np

def pupil(lens):
    m=np.eye(2)
    radius=np.inf
    old=1.
    for c,d,n,a in lens:
        if a/m[1,1]<radius:
            radius=a/m[1,1]
            shift=-m[1,0]/m[1,1]
        m=np.array([[1,0],[-d/n,1]])@np.array([[1,c*(n-old)],[0,1]])@m
        old=n
    return radius,shift

@lru_cache(None)
def grid(rings,angles,phase):
    nodes,w=np.polynomial.legendre.leggauss(rings)
    r=20*np.sqrt((nodes+1)/2)
    phi=2*np.pi*(np.arange(angles)+phase)/angles
    return (np.outer(np.exp(1j*phi),r).ravel(),np.tile(w/2,angles)/angles)

def dot(a,b):
    return (a*b).sum(axis=1)

def newton_mask(x,v,c):
    # Diagnostic only. Reject intersections hitting the upstream iteration limit.
    t0=-x[:,0]/v[:,0]
    def update(t):
        p=x+t[:,None]*v
        return (c*dot(p,p)-2*p[:,0])/(2*(c*dot(p,v)-v[:,0]))
    with np.errstate(divide="ignore",invalid="ignore",over="ignore"):
        delta=update(t0)
        t=t0-delta
        for _ in range(4):
            active=np.abs(delta)>1e-5
            delta=np.where(active,update(t),0)
            t-=delta
        return (np.abs(delta)<=1e-5)&(t>=0)

def field(lens,h,shift,rings,angles,phase,limit=False,fold=False):
    pts,w=grid(rings,angles,phase)
    if fold:
        if angles<2 or phase not in (0,.5):
            raise ValueError("need reflection-closed pupil")
        j=np.arange(angles)
        mirror=(-j-int(2*phase))%angles
        keep=np.repeat(j<=mirror,rings)
        mult=np.repeat(1+(j!=mirror).astype(int),rings)
        if h==0:
            keep=np.arange(len(w))<rings
            mult.fill(angles)
        pts,w,mult=pts[keep],w[keep]*mult[keep],mult[keep]
    theta=np.arctan(h/50)
    v=np.tile([np.cos(theta),-np.sin(theta),0.],(len(w),1))
    x=np.column_stack([np.zeros(len(w)),pts.real+shift*theta,pts.imag])-v
    old=1.
    z=0.
    for c,d,n,a in lens:
        # Local coordinates. Solve c |x+t v|^2 = 2 (x+t v)_axis.
        x[:,0]-=z
        b=v[:,0]-c*dot(x,v)
        q=c*dot(x,x)-2*x[:,0]
        disc=b*b-c*q
        t=q/np.maximum(b+np.sqrt(np.maximum(disc,0)),1e-30)
        if limit: converged=newton_mask(x,v,c)
        x+=t[:,None]*v
        normal=c*x
        normal[:,0]-=1
        cos=-dot(v,normal)
        eta=old/n
        k=1-eta**2*(1-cos**2)
        ok=(disc>=0)&(t>=0)&(dot(x[:,1:],x[:,1:])<=a*a)&(cos>0)&(k>=0)
        if limit: ok &= converged
        if not ok.any():
            return dict(h=h,count=0,area=0.,rms_um=None,center=[0.,0.])
        v=eta*v[ok]+(eta*cos[ok]-np.sqrt(k[ok]))[:,None]*normal[ok]
        v/=np.linalg.norm(v,axis=1)[:,None]
        if fold: mult=mult[ok]
        x,w=x[ok],w[ok]
        x[:,0]+=z
        z+=d
        old=n
    t=(z-x[:,0])/v[:,0]
    ok=t>=0
    y=(x+t[:,None]*v)[ok,1:]
    w=w[ok]
    if not len(w):
        return dict(h=h,count=0,area=0.,rms_um=None,center=[0.,0.])
    center=np.average(y,axis=0,weights=w)
    if fold:
        center[1]=0
        if h==0: center[0]=0
    rms=np.sqrt(np.average(dot(y-center,y-center),weights=w))
    return dict(h=h,count=int(mult[ok].sum()) if fold else len(w),area=400*np.pi*w.sum(),rms_um=1000*rms,center=center.tolist())

def score(lens,ref,limit=False,fold=False):
    r,shift=pupil(ref)
    fs=[field(lens,h,shift,50,25,0,limit,fold) for h in (0,7,14,21)]
    thru=sum(f['area'] for f in fs)/4
    spot=sum(f['area']*((f['rms_um'] or 0)/1000)**2 for f in fs)/4/5000
    focal=sum((np.dot(f['center'],f['center'])-f['h']**2)**2 for f in fs[1:])/6
    if thru<1e-6:
        spot=focal=1e6
    d=lens[lens[:,2]>1.001,1]
    penalty=np.sum(np.maximum(1.6-d,0)**2+np.maximum(d-100,0)**2)
    loss=(spot*1000+50*(1-thru/(2*np.pi*r*r))+.01*focal)/51.01+penalty
    return dict(loss=loss,thru=thru,spot=spot,focal=focal,penalty=penalty,fields=fs)

def read_npz(path):
    with np.load(path,allow_pickle=False) as p:
        a=p['lens'].copy()
        a[:,0]*=p['lens_characteristic_curvature']
        a[:,1]*=p['lens_characteristic_thickness']
        assert len(a)==int(p['nsurfaces'])
        return a,float(-p['ray_log_den'])

def geometry(a):
    c,d,n,r=a.T
    assert a.shape[1]==4 and np.isfinite(a).all() and min(n)>0 and min(r)>0
    assert (abs(c)*r<=1+1e-9).all()
    y=np.minimum(r[1:],r[:-1])
    def sag(k):
        return k*y*y/(1+np.sqrt(np.maximum(0,1-(k*y)**2)))
    edge=d[:-1]+sag(c[1:])-sag(c[:-1])
    mat=np.eye(2)
    prev=1.
    for k,t,index,_ in a:
        mat=np.array([[1,t/index],[0,1]])@np.array([[1,0],[-k*(index-prev),1]])@mat
        prev=index
    return dict(efl_mm=-1/mat[1,0],surfaces=len(a),glass=int(sum(n>1.001)),
                groups=int(sum(n<=1.001)),min_center_mm=min(d),min_edge_mm=min(edge),
                max_curvature=max(abs(c)),max_radius=max(r),max_distance=max(d),
                min_glass_mm=min(d[n>1.001]))

def dense(a,ref):
    shift=pupil(ref)[1]
    result={}
    for m in (100,200):
        fs=[field(a,h,shift,m,m//2,.5) for h in np.linspace(0,21,13)]
        for f in fs:
            f['invalid_fraction']=1-f['count']/(m*m//2)
            f['centroid_error_mm']=np.linalg.norm(np.array(f['center'])+[f['h'],0])
        rms=[f['rms_um'] for f in fs]
        assert all(x is not None for x in rms), 'empty field'
        result[str(m)]=dict(mean_um=np.mean(rms),worst_um=max(rms),
                            mean_area=np.mean([f['area'] for f in fs]),fields=fs)
    return result

def pack(out):
    meta=json.loads((out/'meta.json').read_text())
    steps=int(meta['args'][meta['args'].index('--niters')+1])
    hist=np.load(out/'loss_hist.npy')
    times=np.load(out/'time_hist.npy')
    assert len(times)==steps and len(hist)==steps+1
    assert np.all(np.diff(times)>=0) and np.isfinite(times).all()
    ref,j=read_npz(out/'chain_hist/chain_00000.npz')
    rows=[dict(step=0,loss=j,lens=ref.tolist(),kind='init',seconds=0)]
    rows.extend(json.loads(x) for x in (out/'steps.jsonl').read_text().splitlines())
    assert [x['step'] for x in rows]==list(range(steps+1))
    np.testing.assert_array_equal(hist,[x['loss'] for x in rows])
    regens=[x['step']-1 for x in rows if x['kind']=='regenerate']
    np.testing.assert_array_equal(regens,np.load(out/'tour_hist.npy'))
    pool=[]
    for path in sorted((out/'final_reservoir').glob('*.npz')):
        a,j=read_npz(path)
        pool.append(dict(lens=a.tolist(),loss=j))
    assert 1<=len(pool)<=5 and pool[0]['loss']==min(x['loss'] for x in pool)
    return dict(history=rows,pool=pool,steps=steps,seconds=meta['seconds'],regens=len(regens))

def audit(data):
    rows,pool=data['history'],data['pool']
    ref=np.array(rows[0]['lens'])
    best=min(rows,key=lambda row:row['loss'])
    errors=[]
    for row in rows+pool:
        a=np.array(row['lens'])
        assert np.isfinite(a).all() and np.isfinite(row['loss'])
        errors.append(abs(score(a,ref)['loss']-row['loss']))
    report=dict(steps=data['steps'],regens=data['regens'],seconds=data['seconds'],
                best_step=best['step'],last_loss=rows[-1]['loss'],max_abs_error=max(errors),
                mismatches=[i for i,e in enumerate(errors) if e>1e-7],errors=errors)
    for name,row in [('start',rows[0]),('submitted',pool[0]),('history_min',best)]:
        a=np.array(row['lens'])
        report[name]=dict(recorded=row['loss'],geometry=geometry(a),
                          independent=score(a,ref),dense=dense(a,ref))
    return report

if __name__=='__main__':
    p=Path(sys.argv[1])
    if p.is_dir():
        data=pack(p)
        p=p/'archive.json'
        p.write_text(json.dumps(data,allow_nan=False))
    else:
        data=json.loads(p.read_text())
    report=audit(data)
    dest=p.with_suffix('.audit.json')
    dest.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(dest, report['steps'],report['max_abs_error'],len(report['mismatches']))
    for name in ['start','submitted','history_min']:
        r=report[name]
        print(name,r['recorded'],r['independent']['loss'],r['dense']['200']['mean_um'])
    if report['mismatches']:
        sys.exit('Review cross-tracer differences')
