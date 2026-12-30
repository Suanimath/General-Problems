"""A linear shear of signed paraxial coordinates. Preserve two small
numbers directly instead of subtracting heights after rounding."""
from d5_cone import *
import d5_cone as cn
def stable(X,L):
    X=np.atleast_2d(X);L=np.broadcast_to(L,(len(X),2,3))
    f=X[:,8]+100.
    t=X[:,3]*10./(f*L[:,0,1]);g=X[:,4]*10./f;k=X[:,5]*10./(f*L[:,1,1])
    n,m=L[:,:,1].T
    c1,c2,c3=(X[:,:3]*(f[:,None]/100.)).T
    x=-(n-1.)*c1;h=1.+x*t
    u=x+(n-1.)*h*c2
    B=h+u*g;z=u-(m-1.)*c3*B;A=B+k*z
    return np.column_stack([u,-x*t*u,u*t,u*u*g,u*k,A,u/f])
def native(Y):
    u,R,T,D,K,A,p=Y.T
    H=u-R
    return np.column_stack([u,H,T,H+D,K,A,p])
def geometry(Y,L):
    u,R,T,D,K,A,p=Y.T
    n,m=L[:,:,1].T
    t=T/u;g=D/(u*u);k=K/u;h=1.-R/u;B=h+D/u
    z=(A-B)/k
    c1=R/((n-1.)*T)
    c2=(u+R/T)/((n-1.)*h)
    c3=(u-z)/((m-1.)*B)
    c4=-(1.+z)/((m-1.)*A)
    return np.column_stack([t,g,k,z,A,c1,c2,c3,c4,B])
def optical0(Y,L):
    a=geometry(Y,L);f=Y[:,0]/Y[:,6]
    n,m=L[:,:,1].T
    return np.column_stack([a[:,5:8]*(100./f[:,None]),f*n*a[:,0]*.1,f*a[:,1]*.1,f*m*a[:,2]*.1,0.*f,.5+0.*f,f-100.])
def validate2(tag='d5_shear',num='16000'):
    X,I=archived(int(num));L=G[I]
    raw=encode(X,L);alt=stable(X,L)
    x=decode(raw,L);y=optical0(alt,L)
    near=abs(alt[:,0])<1.e-4
    out=dict(total=len(X),small=int(sum(near)),groups=[])
    for label,z in [('original',x),('shear',y)]:
        err=abs(z[:,:6]-X[:,:6])/(1.+abs(X[:,:6]))
        mx=err.max(1)
        i=int(np.argmax(mx))
        rep=dict(model=label,worst=float(mx[i]),index=i,u=float(raw[i,0]),coordinate=int(np.argmax(err[i])),
            small=float(mx[near].max()),over1e7=int(sum(mx>1.e-7)),by_coordinate=err.max(0).tolist())
        out['groups'].append(rep);print(label,rep,flush=True)
    dif=abs(native(alt)-raw)/(1.+abs(raw))
    out['coordinate']=float(dif.max())
    assert out['coordinate']<1.e-9 and out['groups'][1]['worst']<1.e-7
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
