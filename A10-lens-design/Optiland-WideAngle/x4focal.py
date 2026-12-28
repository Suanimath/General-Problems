"""Release focal length and nominal f-number inside the original limits.

A cemented 3/4 surface removes two geometric chart entries. They can
temporarily store the focal coordinates, with the proper chain rule.
All optical calls and all saved designs use actual E and f/# as usual.
"""
from x4sparse import *
from x4corner import SharedRows

class Zoom(SharedRows):
    def physical_coordinates(self,x):
        y=merge(x)
        y[33]=x[33]+x[31]
        y[34]=x[34]+.02*x[21]
        return y
    def evaluate(self,x,n,m):
        y=self.physical_coordinates(x)
        r,g,M=super().evaluate(y,n,m)
        def release(a):
            v=a.j.copy()
            v[...,31]=v[...,33]
            v[...,21]=.02*v[...,34]
            return D(a.v,v)
        r=release(r);g=release(g)
        E,F=y[33:35]
        a,b,c,d=self.starts
        j=np.eye(len(y));u=j[33]+j[31];v=j[34]+.02*j[21]
        extra=D([E-a,b-E,F-c,d-F],np.stack((u,-u,v,-v)))
        return r,cat([g[:-12],extra,g[-12:]]),M

def chart(src,floor,fix=None):
    cfg=json.load(open('models/'+src+'.json'))
    job,x=design_point(src,fix=fix)
    job.__class__=Zoom
    job.floor=float(floor)
    guard=cfg['gap']/.0003
    job.starts=(23.54,24.46,3.81,4.19) if guard>10 else (23.52001,24.47999,3.800002,4.199998)
    if guard>=175:job.starts=(23.58,24.42,3.82,4.18)
    if 'axial_margin_mm'in cfg:
        job.margin=float(cfg['axial_margin_mm'])
        job.starts=tuple(cfg['nominal_bounds'])
        a,b,c,d=job.starts
        assert 23.52<a<b<24.48 and 3.8<c<d<4.2 and job.margin>0.
    assert x[31]==0. and x[21]==0.
    return job,x

def refine(src,dst,floor='.65',mode='full',edge='max',cap='same'):
    assert dst.startswith(('x4','s4'))and not Path('models/'+dst+'.json').exists()
    tick=time.monotonic()
    job,x=chart(src,floor,[True]*8)
    assert edge in ('max','split')
    job.split_cap=(edge=='split')
    if cap!='same':
        job.cap_limit=float(cap)
        assert .90<job.cap_limit<=.9997
    y=merge(np.r_[load(src)[0],x[33:35]])
    job.zero=int(np.argmax(abs(y[:16])))
    a,b,c,d=job.starts
    # The maximum of two radii may have a corner. Test all Jacobian
    # entries on a nearby one-sided chart and keep the true start intact.
    probe=y.copy()
    if job.split_cap:
        probe[31]=.021 if y[33]<24. else -.021
        # A focal rescaling alone leaves ratios of radial supports fixed.
        # Move the f-number too, to get an unambiguous one-sided normal.
        probe[21]=.0205
    r,g,_=state(job,probe,4,5,0)
    step=np.zeros(len(y));step[21]=.38;step[31]=.79
    h=3.e-6
    l,u,_=job.evaluate(probe-h*step,4,5)
    v,w,_=job.evaluate(probe+h*step,4,5)
    err_g=np.max(abs((w.v-u.v)/(2.*h)-g.j@step))
    err_s=abs((val(v)-val(l))/(2.*h)-.25*r.v@(r.j@step))
    assert err_g<1.e-5 and err_s<1.e-6,(err_g,err_s,int(np.argmax(abs((w.v-u.v)/(2.*h)-g.j@step))))
    print('test',src,err_g,err_s,flush=True)
    plan=dict(full=[(6,7,36,256),(8,10,26,256)],small=[(6,7,23,256),(8,10,19,256)],
       tight=[(8,10,23,256),(10,12,18,256)],short=[(6,7,35,256)])
    trace=[]
    for n,m,count,disk in plan[mode]:
        with contextlib.redirect_stdout(io.StringIO()):
            y=solve(job,y,n,m,count,disk,True,lm=3.e-7,marker=trace,limit=.35)
        print(src,dst,n,trace[-1]['raw'],trace[-1]['slack'],trace[-1]['accepted'],job.physical_coordinates(y)[33:35],flush=True)
    r,g,_=state(job,y,n,m,disk)
    z=job.physical_coordinates(y)
    r2,g2,_=SharedRows.evaluate(job,z,n,m)
    assert abs(val(r)-val(r2))<1.e-12
    assert np.max(abs(np.r_[g.v[:-16],g.v[-12:]]-g2.v))<1.e-9
    v=mtf(joint(z,job.I),256)
    w=dict(source=src,estimate=v['score'][0],T_min=float(np.min(v['absorption_only_transmission'])),
        slack=float(min(g.v)),safety=job.gap/.0003,exposure=job.floor,elapsed=time.monotonic()-tick,
        solver=trace,cap_limit=job.cap_limit,distortion=job.dlimit,E=z[33],F=z[34],bounds=job.starts,mtf=v,
        edge=edge,derivative_error_g=err_g,derivative_error_s=err_s)
    Path('runs/'+dst+'_wave.json').write_text(json.dumps(w,indent=1)+'\n')
    print('chosen',dst,w['estimate'],w['T_min'],z[33:35],w['slack'],round(w['elapsed'],2),flush=True)
    assert w['slack']>-1.e-7 and 23.52<z[33]<24.48 and 3.8<z[34]<4.2
    save(dst,z[:33],job.I,13,*z[33:35],joint=True,contact_after_element=3,predicted=val(r),gap=job.gap,
         margin=w['slack'],cap_limit=job.cap_limit,dlimit=job.dlimit)
if __name__=='__main__':
    for spec in sys.argv[1:]:refine(*spec.split(','))

