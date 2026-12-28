"""Check 17 second variations by tracing the actual contact manifold.

The perturbations retain all eight active reserves and release no contact.
These are numerical probes of the branch, not new official lens scores.
"""
import math
from f4_kkt import *
import physical_check as independent

def physical(model,x):
    n=np.ones(13,dtype=T);n[1::2]=model.glass[:,1]
    A=T(1.);C=T(0.)
    for j in range(12):
        C-=A*x[j]*(n[j+1]-n[j])/100
        if j==5:height=A
        if j<11:A+=C*x[12+j]/n[j+1]
    scale=-x[24]*C
    return np.r_[100*scale/x[:12],x[12:23]*scale,(-A/C+x[23]/20)*scale,height*x[24]/(2*x[25])]
def retrace(model,p,x):
    # Independently trace the shifted-grid physical prescription.
    pars=physical(model,x)
    u=p.f.copy()
    u[:,0]=1./pars[:12];u[:,1]=pars[12:24]
    u[:,5]=model.eval(x,(3,8))[28:,0]
    u[5,5]=p.a=float(pars[24])
    p.rad=np.repeat(np.max(u[:,5].reshape(6,2),axis=1),2)
    test=np.array([p.image(u,t,16,64)for t in p.angles])
    return dict(shifted_score=float(np.mean(test[:,0]**2)/625),
                minimum_sampled_clearance_mm=float(test[:,6].min()),noncrossing_mm=p.check(u),
                max_aim=float(test[:,7].max()))
def main(key='f4c',tag='f4tangent'):
    mod=ct.CDLL('runs/f4libphysical.so')
    mod.shoot.argtypes=[ct.c_int]*3+[ct.c_double]*2+[ct.c_void_p]*3
    independent.build=lambda:mod
    p=independent.Prescription(key)
    z=Local(read(key));x0=np.load('runs/'+key+'_kkt.npz')['x']
    par=physical(z,x0)
    center=np.r_[1./p.f[:,0],p.f[:,1],p.a]
    mismatch=vmax(par-center)
    assert mismatch<5.e-11
    ev,g,c,A=z.sample(x0)
    normals=np.linalg.qr(A.T.astype(float))[0].astype(T)
    pilot=np.load('runs/'+key+'_local.npz')
    rho,E=np.linalg.eigh(pilot['restricted'].astype(float))
    D=pilot['tangent']@E.astype(T)
    assert vmax(D.T@D-np.eye(17))<1.e-11 and vmax(A@D)<1.e-10
    def retract(d):
        x=offset(x0,d)
        for j in range(5):
            _,_,s,B=z.sample(x,(3,8))
            if vmax(s)<1.e-15:return x
            x=offset(x,normals@dense_solve(B@normals,-s))
        raise RuntimeError('normal correction failed')
    def values(d):
        x=retract(d)
        v,g,s,B=z.sample(x)
        stats=retrace(z,p,x)
        assert vmax(s)<2.e-14 and stats['noncrossing_mm']>0.
        assert stats['minimum_sampled_clearance_mm']>0 and stats['max_aim']<1.e-9
        error=abs(float(v/625)-stats['shifted_score'])
        assert error<2.e-13
        return x,v,dict(stats,score=float(v/625),primal=vmax(s),delta_mm=vmax(physical(z,x)-center),
                        difference_independent=error)
    rows=[];archive=[]
    for j,eig in enumerate(rho):
        d=D[:,j];h=min(1.e-4,.001/math.sqrt(eig))
        probe=T('1.e-7')
        scale=vmax((physical(z,offset(x0,d*probe))-physical(z,offset(x0,-d*probe)))/(2*probe))
        h_small=2.90e-6/scale
        tests=[];shapes=[]
        for t in (h,.5*h,h_small):
            v,y,r=values(d*t);u,w,s=values(-d*t)
            hess=float(((y-ev)+(w-ev))/T(t)**2)
            tests.append(dict(step=t,plus=r,minus=s,measured=hess,relative=abs(hess/eig-1.)))
            shapes.append(np.stack((v,u)))
        extrap=(4*tests[1]['measured']-tests[0]['measured'])/3
        row=dict(axis=j,expected=eig,extrapolated=extrap,relative=abs(extrap/eig-1.),records=tests)
        print(j,eig,'measured',extrap,'relative',row['relative'],'width',tests[2]['plus']['delta_mm'],flush=True)
        assert max(tests[2][k]['delta_mm']for k in ('plus','minus'))<3.e-6
        rows.append(row);archive.append(np.stack(shapes))
    uniform=[r['records'][2][k]for r in rows for k in ('plus','minus')]
    all_probes=[s[k]for r in rows for s in r['records']for k in ('plus','minus')]
    lower=json.loads(Path('runs/f4pairAbsolute.json').read_text())['bound'][0]
    assert all(t['score']>lower and t['shifted_score']>lower for t in uniform)
    summary=dict(key=key,center=float(ev/625),mechanical_mismatch_mm=mismatch,count=len(all_probes),
                 max_absolute_score_error=max(p['difference_independent']for p in all_probes),
                 worst_relative_curvature_error=max(t['relative']for t in rows),
                 all_positive=all(t['extrapolated']>0. for t in rows),
                 max_residual=max(p['primal']for p in all_probes),
                 min_separation_mm=min(p['noncrossing_mm']for p in all_probes),
                 uniform_count=len(uniform),min_uniform_score=min(p['score']for p in uniform),certified_lower=lower)
    print(summary)
    np.savez('runs/'+tag+'.npz',x=np.stack(archive),directions=D)
    write(tag,dict(summary=summary,rows=rows))
if __name__=='__main__':
    main(*sys.argv[1:])
