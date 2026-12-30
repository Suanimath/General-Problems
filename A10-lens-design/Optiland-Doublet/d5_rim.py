"""Boundary first variation for the entrance pupil. Virtual shifts and
fractional sag are optically diagnostic only. They never write prescriptions.
Interior blur is evaluated at an optimal common detector and one centroid
per field. Rim samples have vanishing test weight and do not set the focus.
"""
from d5_allstop import *
from scipy.optimize import brentq
def custom(src):
    a=allsource(src)
    old='            double ux=0.,uy=si;'
    assert a.count(old)==1
    return a.replace(old,'''            if(slot!=10)return -13;
            const double rho=X*X+Y*Y;
            double sag=E*c[0]*rho/(1.+sqrt(1.-E*c[0]*c[0]*rho));
            Y-=si/co*(z[6]+z[7]*sag);
'''+old)
@lru_cache(None)
def lib1():
    return use_with(kernel.__wrapped__,dict(scaled=custom))()
def rim_nodes(n,m,u):
    p=nodes(n,m)
    r=np.arange(u+1)*np.pi/u
    W=np.ones(u+1)/u;W[[0,-1]]*=.5
    return np.ascontiguousarray(np.vstack([p,np.column_stack([np.sin(r),np.cos(r),W*1.e-34])]),float),W
@lru_cache(None)
def beam(n,m,u):
    p,w=rim_nodes(n,m,u)
    return p,w
def direct(x,i,E,offset=0.,sag=0.,n=10,m=22,u=64,beta=1.):
    z=x.copy();z[6]=offset;z[7]=sag
    p,w=beam(n,m,u);p=p.copy();p[0,:2]=[E,beta]
    f=use_with(ref.trace,dict(kernel=lib1,nodes=lambda *args:p))
    a,_,q=f(z,i,10,n,m)
    return float(a@a),a.reshape(3,3,len(p),2),p,w
def gradient(x,i,E=1.,n=10,m=22,u=64,beta=1.):
    R=6.25;si=np.sin(np.arange(3)*np.pi/120.)
    base,a,p,w=direct(x,i,E,n=n,m=m,u=u,beta=beta)
    # Each returned squared component already contains w_j * 2500 / 9.
    v=(a*a).sum(axis=-1)
    t=-si[:,None]/np.sqrt(1.-E*si[:,None]**2)
    edge=t*2/R*(v[:,:,-u-1:]*p[-u-1:,1]).sum(-1)/1.e-34
    c=x[0]/100.
    h=E*c*R*R/(1.+np.sqrt(1.-E*(c*R)**2))
    p[0,:2]=0.
    dh=E*c*(R*p[:,1])/np.sqrt(1.-E*(R*c)**2*np.sum(p[:,:2]**2,1))
    volume=-t*(v*dh).sum(axis=-1)
    return dict(base=base,epsilon=E,by_field_color=edge.tolist(),shift_gradient=float(edge.sum()),
        sag_gradient=float(edge.sum()*h+volume.sum()),sag_edge=float(edge.sum()*h),sag_volume=float(volume.sum()),
        volume_colors=volume.tolist())
def diff(fun,h):
    return (fun(-2*h)-8*fun(-h)+8*fun(h)-fun(2*h))/(12*h)
def run(tag='d5_rim',base='d5_bestApex'):
    x,i,s=load(base);assert s==10
    tic=time.monotonic()
    knots=list(np.linspace(0.,1.25,51))
    rows=[gradient(x,i,e)for e in knots]
    root={}
    for field in ['shift_gradient','sag_gradient']:
        f=lambda e:gradient(x,i,e,16,32,128)[field]
        root[field]=[brentq(f,a['epsilon'],b['epsilon'],xtol=5.e-12)for a,b in zip(rows,rows[1:]) if a[field]*b[field]<0.]
    print('crossings',root,flush=True)
    checks=[]
    for E in (0.,.5,.95,1.,1.05,1.125,1.25):
        g=gradient(x,i,E,16,32,128)
        g['diff']=diff(lambda t:direct(x,i,E,t,0.,16,32,128)[0],.001)
        g['sag_diff']=diff(lambda t:direct(x,i,E,0.,t,16,32,128)[0],.01)
        g['sag_actual']=direct(x,i,E,0.,1.,16,32,128)[0]-g['base']
        q,h,u=ray(x,i,0,E,1.,16,32)
        g['slot0_difference']=(q@q)-g['base']-g['sag_actual']
        checks.append(g)
        print(E,g['shift_gradient'],g['diff'],g['sag_gradient'],g['sag_diff'],g['sag_actual'],g['slot0_difference'],flush=True)
        assert abs(g['slot0_difference'])<1.e-10
    info=dict(key=base,scaled_values=rows,roots=root,dense=checks,elapsed=time.monotonic()-tic)
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

