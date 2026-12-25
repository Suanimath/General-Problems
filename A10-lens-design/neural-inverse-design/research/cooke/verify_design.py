"""C17 cross-evaluator. No design step may read this file's measurements."""
import csv
from time import perf_counter
import numpy as np
from flint import arb as A,ctx
from common import BASE,Guard,save,read
from shape import Profile,minimum,product,check
from frontier import RADIUS,distortion,track,folder
from upstream import make,residual,rt
from geometry import clearance
from intervals import RealMerit
from cubic_bound import must

def dense_rule(n,m,edge=0):
    a=product(n,m)
    if not edge:return a
    phi=np.linspace(0,np.pi,edge)
    return np.vstack((a,np.c_[np.sin(phi),np.cos(phi),np.zeros(edge)],[0.,0.,0.]))

def dense(p,fields,rule):
    h=np.deg2rad(fields*p.spec.field)
    y=[];info=[]
    for t in h:
        value,_,data=p.field(t,rule,diagnostic=True)
        y.append(value);info.append(data)
    y=np.array(y)
    dist=distortion(y,h,p.spec)
    radii=np.max([row['radius'] for row in info],axis=0)
    actual=clearance(p.system,radii)
    fixed=clearance(p.system,RADIUS[[0,0,1,1,1,2,2]])
    margin=RADIUS-actual['semi']
    return dict(n_trace=sum(i['n'] for i in info),rms=y[:,0],area=y[:,1],centroid_y=y[:,2],
        dist_frac=dist,peak_dist=max(abs(dist)),efl=p.system.paraxial().efl,fn=p.system.paraxial().f_number,
        rms_mean=y[:,0].mean(),worst=max(y[:,0]),rms_axis=y[0,0],rms_edge=y[-1,0],
        area_mean=y[:,1].mean(),area_axis=y[0,1],area_edge=y[-1,1],
        determinant_min=min(i['det'] for i in info),forward_dz_min=min(i['dz'] for i in info),
        aim_max=max(i['aim'] for i in info),actual=actual,fixed=fixed,margin=margin,
        track=track(p)[0],stop=p.a,
        c=[r.c for r in p.system.surfaces],t=[r.thickness for r in p.system.surfaces])

def cross_one(p,h):
    """Use the upstream bundle implementation, aim=True, both halves, finite
    differences only for d(stop)/d(entrance). No local rays in the estimate."""
    half=product(10,19)
    g=np.vstack([half,half*[-1.,1.,1.]])
    x,y,w=g.T
    a=p.a
    def trace(sw):
        root=sw.rays(h,x,y,aim=True)
        ray=sw.trace(root,clip=False)
        must(ray.valid.all(),'pyoptics real aiming')
        e=np.max(abs(ray.points[5,:,:2]-a*g[:,:2]))
        def stop(delta):
            tr=sw.trace(rt.Rays(root.points+delta,root.directions,root.opl),clip=False,last=4)
            must(tr.valid.all(),'pyoptics shifted rays')
            return tr.points[-1,:,:2]
        def estimate(step):
            M=np.stack([(stop(d)-stop(-d))/(2*step) for d in np.eye(3)[:2]*step],axis=2)
            return np.linalg.det(M)
        j=estimate(1.e-4)
        way=(4*estimate(5.e-5)-j)/3
        must(min(way)>0 and e<1.e-7,'aim / Jacobian')
        return ray.points[-1,:,:2],np.pi*a*a*np.cos(h)*w/(6*way),e,max(abs(way-j))
    obs=[trace(sw) for sw in p.waves]
    points=np.vstack([d[0] for d in obs]);mass=np.concatenate([d[1] for d in obs])
    W=mass.sum()
    mean=mass@points/W
    R=1000*np.sqrt(mass@((points-mean)**2).sum(axis=1)/W)
    return np.array([R,W,*mean,max(d[2] for d in obs),max(d[3] for d in obs)])

def independent(p):
    pcts=np.r_[0.,(np.arange(19)+.5)/19,1.]
    ref=np.array([cross_one(p,h) for h in np.deg2rad(pcts*p.spec.field)])
    mine,_=p.sweep(pcts,product(18,36))
    return dict(fields=pcts,upstream=ref,own=mine,err_rms=max(abs(ref[:,0]/mine[:,0]-1.)),
                err_area=max(abs(ref[:,1]/mine[:,1]-1.)),err_cx=max(abs(ref[:,2])),
                err_cy=max(abs(ref[:,3]-mine[:,2])),aim_max=max(ref[:,4]),jac_step=max(ref[:,5]))

def summarize(base,a):
    gain=1-np.array(a['rms'])/np.array(base['rms'])
    flux=np.array(a['area'])/np.array(base['area'])-1
    return dict(min_rms_gain=gain.min(),min_gain_index=np.argmin(gain),mean_gain=1-a['rms_mean']/base['rms_mean'],
        worst_gain=1-a['worst']/base['worst'],axis_gain=gain[0],edge_gain=gain[-1],
        min_area_gain=flux.min(),min_area_index=np.argmin(flux),area_mean_gain=a['area_mean']/base['area_mean']-1,
        all_gains=bool(min(gain)>0 and min(flux)>=0),geometry=bool(min(a['margin'])>0 and a['fixed']['min_gap']>1),
        distortion_gain=base['peak_dist']-a['peak_dist'],track_saved=base['track']-a['track'],
        min_gap_change=a['fixed']['min_gap']-base['fixed']['min_gap'])

def run():
    check()
    out=folder/'validation'
    guard=Guard(out)
    ctx.prec=224
    fields=np.linspace(0.,1.,321)
    main=dense_rule(18,36,129)
    coarse=dense_rule(11,21)
    score=RealMerit(branch_check=True)
    cases=['reference','protected','flux','light','joint','high']
    summary={}
    for j,name in enumerate(cases):
        t=perf_counter()
        x=minimum() if j==0 else np.array(read(folder/f'{name}.json')['x'])
        p=Profile(x)
        a=dense(p,fields,main)
        b,_=p.sweep(fields,coarse)
        a['field_fraction']=fields
        a['density_R']=max(abs(b[:,0]/a['rms']-1))
        a['density_A']=max(abs(b[:,1]/a['area']-1))
        a['density_y']=max(abs(b[:,2]-a['centroid_y']))
        a['x']=x
        a['J_arb']=score([A(str(z)) for z in x]).a.str(30)
        r=residual(make(),x)
        a['J']=r@r
        if j==0:base=a
        a['vs_base']=summarize(base,a)
        if name in ('reference','protected','light'):
            a['second_evaluator']=independent(p)
        a['elapsed_s']=perf_counter()-t
        save(out/f'{name}.json',a)
        v={k:z for k,z in a.items() if k not in ('field_fraction','rms','area','centroid_y','dist_frac','second_evaluator')}
        if 'second_evaluator' in a:
            v['independent']={k:z for k,z in a['second_evaluator'].items() if np.isscalar(z)}
        summary[name]=v
        print(name,'sec',round(a['elapsed_s'],2),'mean',a['rms_mean'],'worst',a['worst'],
              'min gain',v['vs_base']['min_rms_gain'],'density',a['density_R'],
              'external',v.get('independent',{}).get('err_rms'),flush=True)
        guard.tick(j+1,len(cases),True)
    save(out/'summary.json',summary)
    with (out/'fields.csv').open('w',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['method','field_deg','rms_um','projected_mm2','centroid_mm','distortion_fraction'])
        for name in cases:
            v=read(out/f'{name}.json')
            for h,r,z,c,k in zip(fields,v['rms'],v['area'],v['centroid_y'],['']+v['dist_frac']):
                w.writerow([name,20*h,r,z,c,k])
    with (out/'prescriptions.csv').open('w',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['method','index','surface','curvature_mm^-1','thickness_mm','medium_after','semi_diameter_mm'])
        for name in cases:
            v=summary[name]
            for i,(c,t,g,r) in enumerate(zip(v['c'],v['t'],['N-SK16','air','N-F2','air','air','N-SK16','air'],
                 [RADIUS[0],RADIUS[0],RADIUS[1],RADIUS[1],v['stop'],RADIUS[2],RADIUS[2]])):
                w.writerow([name,i+1,'stop' if i==4 else 'sphere',c,t,g,r])

if __name__=='__main__':run()
