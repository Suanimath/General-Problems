"""Inverse design from d-line spherical aberration, coma and two
paraxial colour responses. Only original optical quantities can pass
the final filter. The Bezoutian determinant provides candidate roots.
"""
from d5_ringspectral import *
import d5_ringscan as rs
def specs(mode):
    if mode=='focus':return [('blue',0),('red',0)]
    if mode=='chief':return [('blue',1),('red',1)]
    if '+' in mode:
        a,b=mode.split('+')
        return [(a,0),(b,1)]
    return [(mode,0),(mode,1)]
def solve2(L,x,u,goal,nom,mode='fc',steps=4,lo=-12.,hi=12.):
    n,m=L[:,:,1].T
    prepared=data2(x,u,n,m,goal)
    A,B=[spcoef(x,u,L,goal,nom,wave,j,prepared)[0]for wave,j in specs(mode)]
    # z-degree bound 4,4,3,1 on the cubic's consecutive coefficients.
    for mat in (A,B):
        mat[2]=mat[2][:,:4]
        mat[3]=mat[3][:,:2]
    p=bezout(A,B)[0]
    assert p.shape[1]<=20
    ok=np.flatnonzero(np.isfinite(p).all(1)&(np.max(abs(p),1)>0.))
    i,j,z=proots(p[ok],lo,hi);i=ok[i]
    with np.errstate(all='ignore'):
        t=nearest((apply(A,i,z),apply(B,i,z)))
        z,t,err=correct(i,z,t,A,B,steps)
        g=np.broadcast_to(goal,(len(L),4))[i]
        Y=stable_y(x[i],u[i],n[i],m[i],g,z,t)
    return i,j,Y,t,err
def solve0(d,L,ids,shape,goal,nom,kind):
    if kind in ('sigma','t'):
        return solve_sigma(L,*rs.guesses(d,L,ids,shape),goal,method=kind,steps=3)
    x,u=rs.guesses(d,L,ids,shape)
    return solve2(L,x,u,goal,nom,kind)
def request_ok(kind,err,Y,nom,goal,real,y):
    if kind in ('sigma','t'):return np.max(abs(real-goal)/(1.+abs(goal)),axis=1)
    e=np.max(abs(real[:,:2]-goal[:2])/(1.+abs(goal[:2])),axis=1)
    for wave,j in specs(kind):
        e=np.maximum(e,abs((y-nom)[:,:,j]@np.asarray(FC_WEIGHTS[wave])))
    return e
def run(tag='d5_specScan',keys='d5_bestApex,mix2',sample='14000',cap='64',seed='19721',
        methods='fixed|baseline,power|sigma,power|fc,fixed|fc,power|blue,power|red,power|focus,power|chief,power|fc+sec,power|sec+fc,prism|fc,lens|fc,pert982|fc,power|fc|cal0.1,power|fc|chrom0.5',
        slot='-1',exclude='1',order='0'):
    old=rs.solve0,rs.request_ok
    try:
        rs.solve0,rs.request_ok=solve0,request_ok
        rs.run(tag,keys,sample,cap,seed,methods,slot,exclude,order)
    finally:rs.solve0,rs.request_ok=old
def recover_test(tag='d5_specKnown',num='16000'):
    X,I=archived(int(num));L=G[I];f=100.+X[:,8]
    x,u,_,z0=rays(X,I).T
    goal=mono(X,I);nom=spectral_matrices(X,L)[1]
    tic=time.monotonic()
    out=dict(total=len(X),methods={});store={}
    for kind in ('fc','focus','chief'):
        with np.errstate(all='ignore'):
            i,j,Y,t,err=solve2(L,x,u,goal,nom,kind)
            v=recover(Y,I[i],f[i])
        dx=np.max(abs(v[:,:6]-X[i,:6])/(1.+abs(X[i,:6])),1)
        val=np.full(len(X),np.inf)
        np.minimum.at(val,i,np.nan_to_num(dx,nan=np.inf))
        store[kind]=val
        loss=val>1.e-7
        one=dict(total_roots=len(i),recovered=int(sum(~loss)),outside=int(sum(loss&(abs(z0)>=12.))),
                 baseline=float(val[0]),below1e5=int(sum(val<1.e-5)),median=float(np.median(val)))
        assert np.isfinite(val[0])
        out['methods'][kind]=one
        print(kind,one,round(time.monotonic()-tic,2),flush=True)
    out['union']=int(sum(np.min(list(store.values()),axis=0)<1.e-7))
    file=Path('runs/'+tag+'.npz');np.savez_compressed(file,**store)
    out['sha256']=hashlib.sha256(file.read_bytes()).hexdigest()
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
