"""Continuation in the raw catalogue hull. Rebuild KKT at every accepted step."""
from p4_raw import *
from f4_kkt import linearized,vmax,eiginfo
from p4_joint import schur

def local(x,tag,accuracy=(6,18),save_arrays=True):
    start=time.monotonic()
    z,g=qc.unpack(x)
    c=qc.read('models/f4c.json')
    c['z']=z.tolist()
    b=Joint(c);b.glass=g.astype(T)
    limits=pa.Local(c,list(range(27))).target()
    y=np.r_[b.origin,b.glass.ravel()]
    y,mu,ac,u=pa.polish(b,y,limits)
    H,asym=pa.jets(b,y,mu,accuracy)
    y0=y.copy()
    for i in range(6):
        A=u[ac+1,1:]
        e=u[ac+1,0]-limits[ac]
        grad=u[0,1:26]
        if vmax(grad-mu@A[:,:25])<1.e-12 and vmax(e)<1.e-13:break
        dv=linearized(H[:25,:25],A[:,:25],grad,mu,e)
        y[1:26]+=dv[:25]*S;mu+=dv[25:]
        u=b.matrix(y)
    A=u[ac+1,1:]
    if vmax(y-y0)>1.e-7:H,asym=pa.jets(b,y,mu,accuracy)
    grad=u[0,1:];r=grad-mu@A
    K=schur(H,A)
    Z,L,R,quality=K
    eig=eiginfo(H[:25,:25],A[:,:25])[0]
    rawmin=float(np.min(u[1:28,0]-limits))
    if min(mu)<0 or rawmin< -5.e-9 or min(eig)<0. or vmax(r[:25])>2.e-9:
        raise ArithmeticError((vmax(r[:25]),min(eig),min(mu),rawmin))
    _,I,_=qc.baseline('f4c')
    record=dict(key='f4c',x=y,mu=mu,active=ac,target=limits[ac],z=u,g=grad,r=r[25:],f=u[0,0],H=H,A=A,
        Z=Z,L=L,R=R,limits=limits,virtual=True,I0=I,I1=I,t=0.)

    info=dict(tag=tag,virtual=True,coordinate='raw F,d,C',score_model=float(u[0,0]),rms_um=25.*math.sqrt(u[0,0]),
              active=ac.tolist(),slack=rawmin,stationarity=vmax(r[:25]),duals=plain(mu),
              schur=quality,relative_asymmetry=asym,geometry_eigen_min=float(min(eig)),
              material_eigenvalues=np.linalg.eigvalsh(np.asarray(R,float)).tolist(),
              elapsed=time.monotonic()-start)
    save('runs/'+tag+'_schur.json',info)
    if save_arrays:
        np.savez_compressed('runs/'+tag+'_schur.npz',**record)
    p={k:np.asarray(v,float)if np.asarray(v).dtype.kind=='f'else np.asarray(v)for k,v in record.items()}
    p['cfg']=c;p['I']=I;p['slack']=p['z'][1:28,0]-p['limits'];p['J']=p['z'][1:28,1:]
    return p
def switches(p):
    ev=float(np.min(np.linalg.eigvalsh(p['H'][:25,:25])))
    return Switch(p,reg=max(2.e-8,-ev+2.e-8))
def paths(tag,count=6,rho=.0001,limit=.02,source='p4s'):
    p=load_anchor(source)
    start=time.monotonic()
    X=[];scores=[];rows=[];anchors=[source]
    origin=p['x'][26:].copy()
    for k in range(count):
        A,b=facets(p['x'][26:])
        assert min(b)>-1.e-9
        sw=switches(p)
        success=False
        for retry in range(5):
            m=Trust(p['R'],p['r'],A,b,rho)
            try:
                a,res=m.optimize(110,tol=1.e-6)
                if res['value']> -1.e-13:break
                y,test=real(p,a,sw,True)
            except (ValueError,ArithmeticError,np.linalg.LinAlgError)as e:
                print('skip',e,flush=True);rho*=.24;continue
            if y is not None:
                test['hull_max']=float(max(violation(y)))
                test['distance']=norm(qc.unpack(y)[1].ravel()-origin)
            ratio=test.get('gain',-1.)/max(-res['value'],1.e-20)
            ok=bool(y is not None and test['hull_max']<1.e-10 and ratio>.08 and test.get('polished') and test['min_slack']> -1.e-9)

            print('trust',tag,k,retry,rho,ok,ratio,test.get('rms_um'),test.get('active'),test.get('final_flags'),time.monotonic()-start,flush=True)
            rows.append(dict(iteration=k,trial=retry,rho=rho,accepted=ok,ratio=ratio,model=res,test=test))
            save('runs/'+tag+'.json',rows)
            if not ok:rho*=.30;continue
            name=tag+'a'+str(k)
            try:nxt=local(y,name)
            except (ValueError,ArithmeticError,AssertionError,np.linalg.LinAlgError)as e:
                ok=False;rows[-1].update(accepted=False,reason='anchor solve '+str(e));rho*=.34
                save('runs/'+tag+'.json',rows);continue
            print('next',name,nxt['f'],time.monotonic()-start,flush=True)
            p=nxt;anchors.append(name);scores.append(test['M']);X.append(y)
            np.savez('models/'+tag+'.npz',x=X,score=scores,anchors=anchors)
            if ratio>.80 and norm(a)>.84*rho:rho=min(limit,1.9*rho)
            elif ratio<.28:rho*=.55
            success=True;break
        if not success:break
    print('end',tag,anchors,scores,time.monotonic()-start,flush=True)
if __name__=='__main__'and sys.argv[1]=='path':
    paths(sys.argv[2],int(sys.argv[3]),*map(float,sys.argv[4:6]),*sys.argv[6:])

