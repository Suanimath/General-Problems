"""Transport a *nonzero* chromatic defect to another discrete pair.

Keep the d-line axial heights at every surface, d-line focal length and
first reduced thickness. Match the pupil-pupil and pupil-field components
of the first-order F-C action, not just a prescribed primary achromat.
"""
from r3_glass import G,V,unique,names,load,report,np,Path,json
from r3_pencil import data,para
from base import measure
from project import allpairs
from math import isfinite

def source(key):
    c,t,n=data(key)
    nd,y,v,f,_=para(c,t,n)
    a,b,A=y[1:4];power=-v[2]
    E=t[0]/nd[1];u=t[2];gap=t[1]
    W=A/f+(b-A)**2/u;U=(1.-a)**2/t[0]
    inv=(n[:,0]-n[:,2])/(n[:,1]-1.)
    z=inv[0]*(a*power+U)+inv[1]*(W-b*power)
    m=(b*E*z+inv[0]*b*(a-1.)/nd[1]+inv[1]*(gap*(W-b*power)+a*(u/f+A-b)/nd[3]))/(a*b)
    # Last quantity is common physical defocus, held for comparison.
    return np.array([a,b,A,E,f,z,m,t[3]-f*A]),power


def coefficients(d,material):
    a,b,A,E,f,z,m,defocus=d
    n,r=material[:,1]
    I,J=(material[:,0]-material[:,2])/(material[:,1]-1.)
    # P = alpha + beta/u; lateral condition is (M + N u)P = J(a-b)W.
    U=(1-a)**2/(E*n)
    D=a*I-b*J
    alpha=(z-U*I-A/f*J)/D
    beta=-(b-A)**2*J/D
    M=a*b*m-b*E*z-b*(a-1.)*I/n+J*(a-b)*b-J*a*(A-b)/r
    N=-J*a/(f*r)
    return (N*alpha,M*alpha+N*beta-J*(a-b)*A/f,M*beta-J*(a-b)*(b-A)**2),alpha,beta


def candidates(d,material):
    a,b,A,E,f,z,m,defocus=d
    n,r=material[:,1]
    poly,alpha,beta=coefficients(d,material)
    P,Q,R=poly
    disc=Q*Q-4.*P*R
    if not disc>=0.:return []
    t=-.5*(Q+np.copysign(np.sqrt(disc),Q))
    solutions=[]
    for u in (t/P if P else np.nan,R/t if t else np.nan):
        if not (isfinite(u) and u!=0.):continue
        p=alpha+beta/u
        if not isfinite(p) or p==0.:continue
        c0=(1-a)/(E*(n-1))
        c1=(c0-p/(n-1.))/a
        c2=((b-A)*r/u-p)/((r-1.)*b)
        c3=((b-A)*r/u-1./f)/((r-1.)*A)
        gap=(a-b)/p
        c=np.array([c0,c1,c2,c3])
        t4=np.array([E*n,gap,u,f*A+defocus])
        x=np.r_[100*c[:3],.1*t4[:3],10.*defocus,.5,f-100.]
        solutions.append((c,t4,x))
    return solutions


def independent(c,t,g):
    # Explicit heights for two independent incident columns.  Differentiate
    # Fermat optical length by the index contrast at the frozen d-line path.
    n=np.array([1.,g[0,1],1.,g[1,1],1.])
    J=np.eye(2)
    Y=[]
    for j in range(4):
        Y.append(J[0].copy())
        J[1]-=(n[j+1]-n[j])*c[j]*J[0]
        J[0]+=t[j]/n[j+1]*J[1]
    act=np.zeros((2,2))
    for k in range(2):
        i=2*k
        l,h=Y[i],Y[i+1]
        act+=(g[k,0]-g[k,2])*(c[i]*np.outer(l,l)-c[i+1]*np.outer(h,h)-np.outer(h-l,h-l)/t[i])
    return np.r_[np.array(Y)[1:,0],t[0]/n[1],-1./J[1,0],act[0],J[0,0]/J[1,0]]


def check():
    pairs=allpairs()
    results=[]
    for k in ('r3focus','r2pair01','r3split0','r3split1','r2flint00','r2flint01','r2finite','r2fit180'):
        z,ii,s=load(k)
        d,p=source(k)
        mat=G[ii]
        c,t,g=data(k)
        assert np.array_equal(mat,g)
        assert max(abs(independent(c,t,g)-d))<1.e-11
        roots=candidates(d,mat)
        distance=min(np.max(abs(x[:7]-z[:7]))for c,t,x in roots)
        assert distance<1.e-9
        N=0;err=np.zeros(len(d));pos=0
        for i in pairs[::1621]:
            j=i[::-1]if V[ii[0]]>V[ii[1]]else i
            n=G[j]
            for C,T,_ in candidates(d,n):
                if max(abs(C))>.2 or min(T)<=0. or max(T)>2000.:continue
                pos+=int(min(T[[0,2]])>=2.)
                v=independent(C,T,n)
                err=np.maximum(err,abs(v-d));N+=1
        print('checked',k,'regular',N,'max',max(err),'self',distance)
        assert max(err)<1.e-8 and N>20
        results.append(dict(key=k,moments=d.tolist(),powers=p,check_length=N,
            physical_center_count=pos,max_abs=err.tolist(),self_distance=distance,
            at_original=[dict(z=v.tolist(),lengths=T.tolist())for C,T,v in roots]))
    Path('runs/r3transport.json').write_text(json.dumps(results,indent=2)+'\n')


if __name__=='__main__':check()
