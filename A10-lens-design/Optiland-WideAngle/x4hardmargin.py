"""Constrained refit using different support budgets for optical, mechanical
and axial constraints in a 31-parameter bounded disturbance model.

The sphere is continued away from the equator before enlarging its blank.
All additional margins below tighten the nominal engineering requirements.
Only the optimizer is changed. The 15-face exporter and evaluator are left
untouched. Every configuration must still be rechecked on actual rays.
"""
from x4focal import *
from scipy.optimize import nnls

class StressZoom(Zoom):
    def evaluate(self,x,n,m):
        r,g,M=super().evaluate(x,n,m)
        # Rows 60/61 are BFD and TTL. Keep the shared margin for
        # centre, edge and image clearance. TTL spans all 15 steps.
        g.v[61]-=self.length_extra
        return r,g,M

def follow(src,dst,radial='108',axial='58',dist='.0174',cap='.983',floor='.65',
           E='23.585',F='3.8116',ttl='32',mode='short',air='linked'):
    assert dst.startswith('x4') and not Path('models/'+dst+'.json').exists()
    r,h,d,c,f,E,F,l=map(float,(radial,axial,dist,cap,floor,E,F,ttl))
    assert 20<=r<=220 and 35<=h<=260 and 0<d<.02 and .90<c<=.9997
    assert 23.52<E<23.8 and 3.8<F<3.9 and .120*h<=l<150.
    # These input margins are in microns. The exporter reconstructs
    # radial allowance from cfg['gap'], not from the air target.
    air1=.0003*r if air=='linked'else .001*float(air)
    assert .0025<air1<.09
    job,x=chart(src,f,[True]*8);job.split_cap=True
    job.__class__=StressZoom
    y=merge(np.r_[load(src)[0],x[33:35]])
    job.zero=int(np.argmax(abs(y[:16])))
    tick=time.monotonic();trace=[]
    c0=job.cap_limit;r0=job.gap/.0003;h0=job.margin;d0=job.dlimit
    cfg=json.load(open('models/'+src+'.json'))
    air0=cfg.get('air_target_mm',job.gap)
    length0=cfg.get('length_margin_mm',2.*h0)
    b0=np.array(job.starts);b1=np.array([E,48.-E,F,8.-F])
    def change(p,b):
        v=r0+(r-r0)*b
        job.gap=.0003*v if air=='linked'else air0+b*(air1-air0)
        job.blank_buffer=(1.+.00001*v,.00012*v)
        job.margin=h0+(.00006*h-h0)*b
        job.length_extra=(1.-b)*max(length0-2.*h0,0.)+b*max(.001*l-.00012*h,0.)
        job.cap_limit=c0+(c-c0)*p
        job.dlimit=d0+(d-d0)*b
        job.starts=tuple(b0+(b1-b0)*b)
    if c0>.999 and r0<10. and c<c0:
        # Grazing spherical sag has a singular derivative at cap=1.
        # Take geometric steps in distance to the sphere boundary.
        s=1.-c0
        while s*1.08<1.-c:
            s=min((1.-c),s*2.15)
            q=(s-(1.-c0))/(c0-c)
            change(q,0.)
            with contextlib.redirect_stdout(io.StringIO()):
                y=solve(job,y,4,5,12,0,True,lm=9.e-6,marker=trace,limit=.30)
            print('sphere',dst,job.cap_limit,trace[-1]['slack'],trace[-1]['accepted'],flush=True)
            if trace[-1]['slack']<-.001:raise ValueError('crown not reached')
    schedule=[(.25,4,5,19,0),(.65,4,5,24,0),(1.,5,6,31,0),(1.,6,7,25,256),(1.,8,10,24,256)]
    if mode=='direct':schedule=[(1.,5,6,26,0),(1.,6,7,21,256),(1.,8,10,19,256)]
    if mode=='tight':schedule=[(1.,7,8,25,256),(1.,9,11,27,256)]
    for b,n,m,count,disk in schedule:
        change(1.,b)
        with contextlib.redirect_stdout(io.StringIO()):
            y=solve(job,y,n,m,count,disk,True,lm=1.e-6,marker=trace,limit=.38)
        print('shift',dst,b,n,trace[-1]['raw'],trace[-1]['slack'],trace[-1]['accepted'],job.physical_coordinates(y)[33:35],flush=True)
        if trace[-1]['slack']<-.0003:raise ValueError('buffer not reached')
    a,g,_=state(job,y,n,m,disk)
    z=job.physical_coordinates(y)
    a2,g2,_=SharedRows.evaluate(job,z,n,m)
    assert abs(val(a)-val(a2))<1.e-12 and min(g2.v)>-1.e-7 and min(g.v)>-1.e-7
    s,j,R=joint(z,job.I)
    assert abs(g.v[61]-(80.-s[:,1].sum()-.001*l))<1.e-10
    v=mtf((s,j,R),256)
    free=np.delete(np.arange(33),[6,job.zero])
    active=np.flatnonzero(g.v<2.e-7)
    A=g.j[active][:,free];norm=np.linalg.norm(A,axis=1)
    grad=.25*a.v@a.j[:,free]
    mu,err=nnls((A/norm[:,None]).T,grad,maxiter=800)
    mu/=norm
    prices={str(k):float(val0)for k,val0 in zip(active,mu)}
    info=dict(source=src,estimate=v['score'][0],T_min=float(np.min(v['absorption_only_transmission'])),nominal_bounds=job.starts,
         slack=float(min(g.v)),radial=r,axial=h,air_target_mm=job.gap,axial_margin_mm=job.margin,exposure=f,
         length_margin_mm=.001*l,distortion=d,cap_limit=c,E=z[33],F=z[34],solver=trace,elapsed=time.monotonic()-tick,
         mtf=v,prices=prices,KKT=err,gradient_norm=float(np.linalg.norm(grad)))
    Path('runs/'+dst+'_wave.json').write_text(json.dumps(info,indent=1)+'\n')
    save(dst,z[:33],job.I,13,*z[33:35],joint=True,contact_after_element=3,predicted=val(a),gap=.0003*r,air_target_mm=job.gap,axial_margin_mm=job.margin,
         nominal_bounds=job.starts,margin=info['slack'],cap_limit=c,dlimit=d,length_margin_mm=.001*l)
    print('reserve',dst,info['estimate'],info['T_min'],job.gap,job.margin,info['KKT'],flush=True)

if __name__=='__main__':
    for s in sys.argv[1:]:follow(*s.split(','))

