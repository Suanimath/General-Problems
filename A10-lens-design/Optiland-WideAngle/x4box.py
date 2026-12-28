"""Directional stress tests from the support function of a tolerance box.

No probability is assigned to a manufacturing direction. For each retained
constraint row, replay its most harmful linearized perturbation on the full
nonlinear geometry. Passing those directions does not prove box feasibility.
"""
from x4sensitivity import *
from x4glue import actual

def constraints(s,j,radii):
    E,a,_=para(s,j)
    F=E*a/(2*radii[j])
    R=radii.copy()
    for p in [0,2,7,9,11,13]:R[p:p+2]=max(R[p:p+2])
    R[4:7]=max(R[4:7]);c=s[:,0];d=s[:,1]
    z=np.r_[0.,np.cumsum(d)]
    def sag(q,r):return q*r*r/(1.+np.sqrt(1.-(q*r)**2))
    if max(np.abs(c)*R)>=1.:raise ArithmeticError('spherical edge is outside its cap')
    glass=np.flatnonzero(s[:,3]!=1.)
    assert len(s)==15 and j==5 and list(glass)==[0,2,4,5,7,9,11,13]
    def pair(i,k):
        y=min(R[i],R[k])
        return z[k]-z[i]+sag(c[k],y)-sag(c[i],y)
    rows=dict(centre=d[glass]-2.,edge=np.array([pair(i,i+1)for i in glass])-1.,
        air_axis=d[[1,3,6,8,10,12]],cap=1.-np.abs(c)*R,
        separation=np.array([pair(i,k)for i in range(14)for k in range(i+1,15)]),
        bfd=np.array([d[-1]-12.]),ttl=np.array([80.-d.sum()]),
        E=np.array([E-23.52,24.48-E]),F=np.array([F-3.8,4.2-F]))
    p=np.arange(48)*np.pi/24.
    u=np.column_stack((np.sin(p),np.cos(p)))
    rays=np.vstack((np.zeros((1,2)),u,.5*u))
    clear=[];angles=[];L=[];aim=[]
    for t in range(31):
        for w in range(3):
            h=np.zeros(len(s))
            out=beam(s,j,radii[j],t,w,rays,h)
            L.append(min(out[:,6]));aim.append(max(out[:,7]))
            clear.extend(np.delete(radii-np.sqrt(h),j))
    for t in np.arange(.25,30.01,.25):
        y=beam(s,j,radii[j],t,1,rays[:1])[0,1]
        d=y/(E*np.tan(np.deg2rad(t)))-1.
        angles.extend([.02-d,.02+d])
    rows.update(clearance=np.array(clear),distortion=np.array(angles))
    assert max(aim)<1.e-8
    return rows

def study(key,mode='certified',sample='3',eps='.01'):
    assert key.startswith('x4')
    if mode=='certified':
        report=json.load(open('models/'+key+'.report.json'))
        assert report['eligible']and report['official']
        s,j,R=fixed(report)
        r=np.array([q['clear_radius_mm']for q in report['prescription']['surfaces']])
        sha=hashlib.sha256(Path('models/'+key+'.optiland.json').read_bytes()).hexdigest()
        assert sha==json.load(open('runs/'+key+'_audit.json'))['sha256']
    else:
        assert mode=='development'
        s,j,R=actual(key)
        r=np.array(json.load(open('runs/'+key+'test_face.json'))['clear_radii'])
        sha=hashlib.sha256(Path('models/'+key+'.json').read_bytes()).hexdigest()
    def probe(v):
        a=s.copy();b=r.copy()
        a[:,0]*=(1.+1.e-4*v[:15]);a[:,1]+=.002*v[15:30]
        b[j]=R+.0005*v[30]
        return constraints(a,j,b)
    t0=time.monotonic();h=float(eps)
    nominal=probe(np.zeros(31));names=list(nominal)
    def stack(rows):return np.concatenate([rows[k]for k in names])
    q=stack(nominal)
    assert np.min(q)>0.
    D=np.stack([(stack(probe(d*h))-stack(probe(-d*h)))/(2*h) for d in np.eye(31)],axis=1)
    rad=np.sum(abs(D),axis=1)
    m=q-rad
    split=np.cumsum(np.r_[0,[len(nominal[k])for k in names]])
    groups=[];stress={}
    for k,lo,hi in zip(names,split[:-1],split[1:]):
        js=np.argsort(m[lo:hi])+lo
        ii=js[0]
        directions=[]
        for row in js[:int(sample)]:
            v=-np.sign(D[row]);uid=tuple(v.astype(int))
            if uid not in stress:
                try:
                    a=probe(v)
                    record=dict(direction=v.astype(int).tolist(),minimum={f:float(min(a[f]))for f in names},
                       failure=[f for f in names if min(a[f])<0.])
                except(ArithmeticError,ValueError)as e:
                    record=dict(direction=v.astype(int).tolist(),minimum={},failure=['ray_or_cap'],error=str(e)[:160])
                stress[uid]=record
            directions.append(stress[uid])
        groups.append(dict(group=k,count=int(hi-lo),adverse_local_index=int(ii-lo),nominal_min=float(min(nominal[k])),
            nominal_at_critical=float(q[ii]),linear_budget=float(rad[ii]),linear_margin=float(m[ii]),
            nonlinear_replay=directions[0]['minimum'].get(k),replay_direction=directions[0]['direction']))
    failures={name:sum(name in r['failure']for r in stress.values())for name in names+['ray_or_cap']}
    bad=sum(bool(r['failure'])for r in stress.values())
    doc=dict(key=key,mode=mode,sha256=sha,perturbation_count=31,half_width=dict(curvature_relative=.0001,
        axial_step_mm=.002,stop_radius_mm=.0005),type='Selected worst gradient sign directions. Not a probability or a whole-box proof.',
        step=h,checks=len(q),stress_count=len(stress),failed=bad,by_group=failures,summary=groups,
        tests=list(stress.values()),seconds=time.monotonic()-t0)
    Path('runs/'+key+'_box.json').write_text(json.dumps(doc,indent=1)+'\n')
    print('box',key,len(stress),bad,[(r['group'],round(r['linear_budget'],7),round(r['linear_margin'],7),
        round(r['nonlinear_replay'],7)if r['nonlinear_replay']is not None else None)for r in groups],round(doc['seconds'],2),flush=True)
if __name__=='__main__':
    for key in sys.argv[2:]:study(key,sys.argv[1])

