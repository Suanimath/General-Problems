"""Re-anchor the reduced Lagrangian at an interior point along a glass
path. The index triplets may be fictitious, exclusively for proposing
catalogue combinations to re-optimize and test.
"""
from p4_joint import *
from q4_core import unpack,G,desc,load
from p4_pool import get

def system(pathname,row,index):
    a=np.load('models/'+pathname+'.npz')
    x=a['points'][row,index]
    assert np.isfinite(x).all()
    z,glass=unpack(x)
    cfg=read('f4c');cfg['z']=z.tolist()
    limits=Local(cfg,list(range(27))).target()
    model=Joint(cfg);model.glass=glass.astype(T)
    b=np.r_[model.origin,glass.ravel().astype(T)]
    return model,b,limits,a['I0'],a['ids'][row],a['knots'][index]

def polish(b,x,limits,dense=True):
    quad=(8,22)
    data=b.matrix(x,quad,True)
    s=data[1:28,0]-limits
    active=np.flatnonzero(s<5.e-6)
    for outer in range(6):
        b.ix=1+active
        b.names=[ALL[j]for j in active]
        data=b.matrix(x,quad,False)
        g=data[0,1:26];A=data[b.ix,1:26]
        lam=multipliers(g,A)
        if lam.min()<0:
            active=np.delete(active,lam.argmin())
            continue
        # Reuse the independent geometry-only tracer for the Newton solve.
        H=hessian(b,x[:26],lam*625,2.e-5,quad,True)
        for k in range(9):
            use=(16,64) if k>=4 and dense else quad
            obj,g,e,A=b.sample(x[:26],use,False)
            g/=625
            dv=linearized(H/625.,A,g,lam,e)
            if vmax(dv[:25])>.09:raise ValueError('outside anchor neighbourhood')
            if vmax(dv[:25])<1.e-9 and vmax(e)<1.e-13 and (k>=4 or not dense):break
            x[1:26]+=dv[:25]*S;lam+=dv[25:]
        if lam.min()<0:
            active=np.delete(active,lam.argmin());continue
        data=b.matrix(x,(16,64),False)
        s=data[1:28,0]-limits
        if np.min(s)<-1.e-9 and s.argmin() not in active:
            active=np.union1d(active,[s.argmin()]);continue
        assert max(abs(s[active]))<2.e-9 and s.min()>-2.e-9
        return x,lam,active,data
    raise ValueError('contact change unresolved')

def jets(b,x,mu,quad):
    def L(z):
        q=b.matrix(z,quad,False)
        return q[0,1:]-mu@q[b.ix,1:]
    hs=[]
    for step in (T('5.e-6'),T('2.5e-6')):
        step=np.r_[np.full(25,step),np.full(18,step/20)]
        D=np.r_[T(0),np.ones(43,dtype=T)]
        h0=np.empty((43,43),dtype=T)
        for j in range(43):
            d=np.zeros(44,dtype=T);d[j+1]=S43[j]*step[j]
            h0[:,j]=(L(x+d)-L(x-d))/(2*step[j])
        hs.append(h0)
    H=(4*hs[1]-hs[0])/3
    return (H+H.T)/2,vmax(H-H.T)/vmax(H)


def build_anchor(spec):
    t0=time.monotonic()
    filename,row,where,name=spec.split(',')
    b,x,limits,I0,ids,t=system(filename,int(row),int(where))
    x,mu,active,z=polish(b,x,limits)
    g=z[0,1:];A=z[1+active,1:]
    grad=g-mu@A;f=z[0,0]
    print('smooth',name,'t',t,'score',f,'um',np.sqrt(f*625),'active',active,'residual',vmax(grad[:25]),flush=True)
    H,asym=jets(b,x,mu,(6,18))
    # Full-grid Newton correction with the extended precision Hessian.
    ref=x.copy()
    for _ in range(6):
        A=z[1+active,1:]
        dv=linearized(H[:25,:25],A[:,:25],z[0,1:26],mu,z[1+active,0]-limits[active])
        if vmax(dv[:25])<1.e-11 and vmax(z[0,1:26]-mu@A[:,:25])<1.e-11:break
        x[1:26]+=dv[:25]*S
        mu+=dv[25:];z=b.matrix(x)
    assert vmax(x-ref)<2.e-4 and mu.min()>0
    if vmax(x-ref)>1.e-8:H,asym=jets(b,x,mu,(6,18))
    g=z[0,1:];A=z[1+active,1:]
    grad=g-mu@A;f=z[0,0]
    assert np.min(z[1:28,0]-limits)>-1.e-10
    Z,L,R,quality=schur(H,A)
    vals=eiginfo(H[:25,:25],A[:,:25])[0]
    assert vals.min()>0 and vmax(grad[:25])<5.e-10
    filename_out='runs/'+name+'_schur.npz'
    record=dict(key='f4c',x=x,mu=mu,active=active,target=limits[active],z=z,g=g,r=grad[25:],f=f,H=H,A=A,
        Z=Z,L=L,R=R,limits=limits,virtual=True,I0=I0,I1=ids,t=t)
    np.savez(filename_out,**record)
    result=dict(path=filename,row=int(row),index=int(where),key=name,virtual=True,direction=desc(ids),
        indices=plain(x[26:].reshape(6,3)),coord='F,d,C per element',M=float(f),rms_um=float(np.sqrt(f*625)),
        t=float(t),mu=plain(mu),active=b.names,quality=quality,relative_H_asym=asym,
        primal_inf=vmax(z[1+active,0]-limits[active]),stationarity_inf=vmax(grad[:25]),spectrum=plain(vals),
        elapsed=time.monotonic()-t0,scope='Non-catalogue anchor. Derivatives only. Not a competition score.')
    write(name+'_schur',result)
    print('anchor',name,'quality',quality,'seconds',result['elapsed'],flush=True)
def load_anchor(name):
    f=np.load('runs/'+name+'_schur.npz')
    if 'virtual' not in f:return get(name)
    p={k:(a.astype(float) if a.dtype.kind=='f'else a) for k,a in f.items()}
    p['cfg']=read(str(p['key']))
    p['cfg']['z']=plain(np.r_[p['x'][:23],p['cfg']['z'][23],p['x'][23]])
    p['slack']=p['z'][1:28,0]-p['limits']
    p['J']=p['z'][1:28,1:]
    p['I']=p['I0']
    return p
if __name__=='__main__':
    for spec in sys.argv[1:]:
        try:build_anchor(spec)
        except (ValueError,np.linalg.LinAlgError)as e:print('fail',spec,e,flush=True)

