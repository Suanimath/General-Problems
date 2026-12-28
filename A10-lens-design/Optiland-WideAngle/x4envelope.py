"""Local envelope sensitivities of the raised-clearance design trade-off."""
from x4sparse import *
from scipy.optimize import nnls

def local(key,floor,split=False):
    cfg=json.load(open('models/'+key+'.json'))
    job,x=design_point(key,fix=[True]*8)
    if split:
        from x4corner import SharedRows
        job.__class__=SharedRows;job.split_cap=True
    job.floor=floor
    z,I=load(key);y=merge(np.r_[z,cfg['efl'],cfg['fno']])
    job.zero=int(np.argmax(abs(z[:16])))
    r,g,M=state(job,y,8,10,256)
    pars=np.array([job.gap/.0003,job.cap_limit,y[33],y[34],job.dlimit])
    ids=np.flatnonzero(g.v<(2.e-6 if split else 1.e-6))
    free=np.delete(np.arange(33),sorted(set([6,21,31,job.zero])))
    A=g.j[ids][:,free];size=np.linalg.norm(A,axis=1)
    grad=.25*r.v@r.j[:,free]
    assert min(size)>0. and min(g.v)>-1.e-6
    coeff,res=nnls((A/size[:,None]).T,grad,maxiter=350)
    dual=np.zeros(len(g.v));dual[ids]=coeff/size
    assert min(dual)>=0.
    # Width reserve changes the aperture blank and all mechanical thresholds.
    def support(p):
        s,cap,E,F,d=p
        job.gap=.0003*s;job.margin=.00006*s
        job.blank_buffer=(1.+.00001*s,.00012*s)
        job.cap_limit=cap;job.dlimit=d
        yy=y.copy();yy[33:]=[E,F]
        v,w,_=job.evaluate(yy,8,10)
        return val(v)-dual@w.v
    assert abs(support(pars)-(val(r)-dual@g.v))<1.e-11
    dh=np.array([.02,1.e-5,.000015,2.e-6,1.e-7])
    def finite(j):
        v=np.eye(5)[j]*dh[j]
        return (support(pars+v)-support(pars-v))/(2*dh[j])
    pressure=np.array([finite(j)for j in range(5)])
    exact=.25*r.v@r.j[:,33:35]-dual@g.j[:,33:35]
    mismatch=np.max(abs(pressure[2:4]-exact))
    assert mismatch<1.e-6
    pressure[2:4]=exact
    doc=dict(src=key,compressed_score=val(r),parameters=pars.tolist(),derivatives=pressure.tolist(),
        min_slack=float(min(g.v)),complementarity=float(max(abs(dual*g.v))),grad=float(np.linalg.norm(grad)),
        residual=res,nominal_gradient_error=float(mismatch),active=int(np.sum(dual>1.e-12)))
    if split:doc.update(corner_slack=g.v[-16:-12].tolist(),corner_dual=dual[-16:-12].tolist(),top_cap=float(dual[33]+dual[34]))
    print(key,doc,flush=True)
    return doc,pars,pressure,I

def check(src,dst,tag,floor='.65',mode='max'):
    assert tag.startswith('x4')
    assert mode in ('max','split')
    f=float(floor);a,p,da,I=local(src,f,mode=='split');b,q,db,J=local(dst,f,mode=='split')
    assert np.array_equal(I,J)
    obs=b['compressed_score']-a['compressed_score']
    Fa,Fb=(q-p)*da,(q-p)*db
    mean=(Fa+Fb)*.5
    nominal=mtf(joint(np.r_[load(src)[0],p[2:4]],I),256)['score'][0]
    raised=mtf(joint(np.r_[load(dst)[0],q[2:4]],J),256)['score'][0]
    result=dict(source=a,reserved=b,parameters=['safety','cap','E_mm','nominal_F','absolute_distortion'],
        compression='8 x 10 pupil overlap quadrature on 256 grid',observed_compressed=obs,observed_256=raised-nominal,
       using_first=Fa.tolist(),using_last=Fb.tolist(),trapezoid=mean.tolist(),
       estimate=float(mean.sum()),model_difference=obs-float(mean.sum()))
    Path('runs/'+tag+'_envelope.json').write_text(json.dumps(result,indent=1)+'\n')
    print(tag,mean,obs,raised-nominal,mean.sum(),flush=True)
if __name__=='__main__':check(*sys.argv[1:])

