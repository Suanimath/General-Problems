"""Zero-mean two-colour transfer target from the measured G and C projections.
This frozen-slope optical response is a proposal, not a feasible re-focus.
"""
from d5gc_chart import *
from d5gc_budget import decomposition,FIELDS,KEYS
import audit

def images(key,n,m):
    report=json.loads(Path('models/'+key+'.report.json').read_bytes())
    s=audit.System(report);p,w=audit.pupil(n,m)
    if s.idx!=0 or s.R[0] is not None:raise ValueError('tangent front only')
    def trace():return np.array([[s.trace(t,k,p)[0]for k in range(3)]for t in FIELDS])
    X=trace();s.z[-1]+=1.
    V=trace()-X
    return X,V,p*s.radius,w,w.sum(),s.efl
def columns(X,V,p,f):
    ans=np.zeros((5,*X.shape))
    tan=np.tan(np.deg2rad(FIELDS))
    for j,k in enumerate((0,2)):
        ans[j,:,k]=p
        ans[j+2,:,k,1]=f*tan[:,None]
    ans[-1]=V
    return np.concatenate([X[None],ans])
def gram(z,V,w):
    # Rows correspond to [1, axial F,C, lateral F,C, common focus].
    means=z@w
    D=z-means[...,None]
    U=V-(V@w)[...,None]
    dmu=means-means.mean(2,keepdims=True)
    a=np.sum((U**2)@w,axis=2);b=np.sum((U*D)@w,axis=3)
    ash=np.sqrt(a)
    axial=b/ash-ash*(b.sum(2)/a.sum(1))[:,:,None]
    wdx=(D*np.sqrt(w)).reshape(len(z),-1)
    colour=np.column_stack([dmu.reshape(len(z),-1),axial.reshape(len(z),-1)])
    dc=dmu.reshape(len(z),-1)
    total=(wdx@wdx.T+dc@dc.T)*(1.e6/3.)
    C=colour@colour.T*(1.e6/3.)
    return total-C,C
def transfer(key,n=16,m=64,pen=(1.,16.,.25),direct_check=False):
    x,V,p,w,ws,f=images(key,n,m)
    assert abs(ws-1.)<1.e-12
    v=columns(x,V,p,f)
    G,C=gram(v,V,w)
    q=decomposition(x,V,w)
    assert abs(G[0,0]-q['G'])<1.e-9 and abs(C[0,0]-q['C'])<1.e-9
    out={}
    for scale in pen:
        K=G+scale*C
        D=np.linalg.solve(K[1:,1:],-K[1:,0])
        delta=np.r_[1.,D]
        ag=delta@G@delta;ac=delta@C@delta
        if direct_check:
            test=decomposition(np.einsum('j,jfkan->fkan',delta,v),V,w)
            assert abs(test['G']-ag)<5.e-9 and abs(test['C']-ac)<5.e-9
        out[scale]=dict(change=D.tolist(),FC=[float(D[0]-D[1]),float(D[2]-D[3])],
           secondary=[float(D[0]+D[1]),float(D[2]+D[3])],G=ag,C=ac,predicted=(ag+ac)/1200.)
    return out,G,C
def test(tag='d5gc_target'):
    out=[]
    for key in KEYS:
        t=key_data(key)
        y,G,C=transfer(key,direct_check=True)
        dense,_,_=transfer(key,32,128)
        error=max(abs(np.subtract(y[j]['change'],dense[j]['change'])).max()for j in y)
        ref=t['frame'];L=t['L'][None]
        K=tuple(ref);X=t['X'];Y=t['Y'];Z=t['Z']
        pair=color(K,X,Y,L,Z)
        fit=dict(key=key,pqr=list(K),A=t['M'][0],D=t['M'][3],X=X,Y=Y,P=t['P'].tolist(),gap=t['g'],base=[G[0,0],C[0,0]],
                 FC=[float(i[0])for i in pair],target=y,discrepancy=error)
        out.append(fit)
        print(key,'G,C',fit['base'],'best free',y[1.]['G'],y[1.]['C'],y[1.]['predicted'],'error',error,flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':test(*sys.argv[1:])
