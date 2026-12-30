"""Literal scaling of physical Snell path for validation only.
Compare at nonzero tau; the analytic E=0 model is also compared with an
exact-in-cubic-order 2 by 4 half-pupil quadrature.
"""
from d5_scale import *
def physical_source(src):
    a='stop=6.25*abs(a[1]);'
    b='double si=sin(ang),co=cos(ang);'
    assert src.count(a)==src.count(b)==1
    return src.replace(a,'stop=6.25*sqrt(2.*z[7])*abs(a[1]);').replace(b,
        'double si=sin(ang)*sqrt(2.*z[7]),co=sqrt(1.-si*si);')
literal=use_with(ref.trace,dict(kernel=use_with(kernel.__wrapped__,dict(scaled=physical_source))))
def run(tag='d5_scaledirect',src='d5_apexA'):
    t0=time.monotonic();a=np.load('models/'+src+'.npz')
    rows=[];rng=np.random.default_rng(100583)
    ids=rng.choice(len(a['z']),512,replace=False)
    for ee in (.01,.1,.35,.72,1.,1.08,1.31):
        errors=[];miss=[0,0]
        for idx in ids:
            x,i,s=a['z'][idx],a['I'][idx],a['s'][idx]
            if s not in (0,10):continue
            beta=rng.uniform(.17,2.1)
            u=x.copy();u[6]=beta;u[7]=.5*ee
            glass=G[i];glass=glass[:,1:2]+(glass-glass[:,1:2])*ee*beta
            try:r,g,t=model(u,i,s,3,5)
            except ArithmeticError:r=None
            try:y,h,t2=literal(u,glass,s,3,5)
            except ArithmeticError:y=None
            if r is None or y is None:
                miss[int((r is None)!=(y is None))]+=1
                continue
            errors.append([np.linalg.norm(r-y/ee**1.5)/max(.02,np.linalg.norm(r)),
                           abs(t[21]-t2[21]/ee),abs(g[0]-((h[0]-.005)/ee+.005)),abs(g[5]-h[5])])
        result=dict(E=ee,both=len(errors),both_failed=miss[0],classification_disagreement=miss[1],worst=np.max(errors,axis=0).tolist())
        print(result,flush=True)
        assert max(result['worst'])<1.e-6
        rows.append(result)
    zeros=[]
    for idx in ids:
        x,i,s=a['z'][idx],a['I'][idx],a['s'][idx]
        try:
            p,_,u=evaluate(x,i,s,0.,1.,2,4)
            q,_,v=evaluate(x,i,s,0.,1.,8,20)
        except ArithmeticError:continue
        zeros.append([abs(p@p-q@q)/max(1.e-5,q@q),abs(u[21]-v[21])])
    worst=np.max(zeros,0)
    print('cubature',len(zeros),worst)
    assert len(zeros)>0 and max(worst)<1.e-8
    Path('runs/'+tag+'.json').write_text(json.dumps(dict(seed=100583,source=src,
        literal_source=hashlib.sha256(physical_source(Path('d4_native.cpp').read_text()).encode()).hexdigest(),
        checks=rows,metrics=['relative residual','reduced defocus','scaled distortion','sensor'],limit_count=len(zeros),
        worst_limit_error=worst.tolist(),elapsed=time.monotonic()-t0),indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

