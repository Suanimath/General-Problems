"""KKT tangents, multiplier-corrected reduced Hessian and glass sensitivities."""
import sys,time
from q4_core import *
from scipy.linalg import null_space
from scipy.optimize import nnls
def derivative(x,d,k=7,step=5.e-6):
    directions=np.eye(len(x))[free]/metric[free,None]
    r,s=trace(x,d,k)
    D=[]
    for v in directions:
        rp,sp=trace(x+step*v,d,k)
        rm,sm=trace(x-step*v,d,k)
        D.append(np.r_[rp-rm,sp-sm]/(2*step))
    D=np.asarray(D).T
    return r,s,D[:-40],D[-40:]
def sensitivity(x,d,k=7,step=5.e-6):
    r,s,J,C=derivative(x,d,k,step)
    active=np.flatnonzero(s<1.e-5)
    m=len(geoid)
    g=2*J.T@r
    mu,err=nnls(C[active,:m].T,g[:m])
    L=g-C[active].T@mu
    return r,s,J,C,active,mu,L
def lag_hess(x,d,k=7,step=8.e-5):
    r,s,J,C,act,mul,L=sensitivity(x,d,k)
    m=len(free);n=len(geoid)
    # Differentiate only the term not captured by Gauss--Newton. Remove
    # constants before differencing and avoid subtracting huge J'J terms.
    def D(z):
        u,v=trace(z,d,k)
        return 2*r@(u-r)-mul@(v[act]-s[act])
    e=np.eye(43)[free]*(step/metric[free,None])
    A=np.zeros((m,m))
    for i,u in enumerate(e):
        A[i,i]=(D(x+u)+D(x-u))/step**2
        for j in range(i):
            v=e[j]
            A[j,i]=A[i,j]=(D(x+u+v)-D(x-u+v)-D(x+u-v)+D(x-u-v))/(4*step**2)
    F=2*J.T@J+A
    return dict(x=x,spot=r,slack=s,J=J,C=C,act=act,mul=mul,L=L,nonlinear=A,H=F)
def reduced(model,reg=0.,kind='full'):
    J,C,act=model['J'],model['C'],model['act']
    H=model['H'] if kind=='full' else 2*J.T@J
    n=len(geoid)
    Cx=C[act,:n]
    Cm=C[act,n:]
    # Cx du + Cm dh = 0. The normal part is fixed, tangent part is chosen
    # by minimizing the quadratic Lagrangian.
    T0=np.vstack((-np.linalg.pinv(Cx)@Cm,np.eye(18)))
    V=null_space(Cx)
    U=np.vstack((V,np.zeros((18,V.shape[1]))))
    K=H+np.diag(np.r_[np.full(n,reg),np.zeros(18)])
    D=U.T@K@U
    M=T0-U@np.linalg.solve(D,U.T@K@T0)
    R=M.T@K@M
    RG=2*(J@M).T@(J@M)
    R=(R+R.T)/2
    E=np.linalg.eigvalsh(D)
    return M,R,E,RG
def main(file='q4base',key='fixed2',k='7',eps='8e-5'):
    t=time.perf_counter()
    x,i,d=baseline(key)
    assert lens.MODE==d['slot']==11
    mod=lag_hess(x,d,int(k),float(eps))
    m=len(geoid)
    tr={}
    for kind in ('full','gn'):
        M,R,E,RG=reduced(mod,kind=kind)
        W,U=np.linalg.eigh(R)
        print(kind,'shape, reduced, residual min/max',E[[0,-1]],W[[0,-1]],np.linalg.eigvalsh(RG)[[0,-1]])
        tr[kind]=dict(shape_spectrum=E.tolist(),reduced_spectrum=W.tolist(),negative_count=int(sum(W<0.)))
    L=mod['L'];g=2*mod['J'].T@mod['spot']
    print('norms',np.linalg.norm(L[:m]),np.linalg.norm(g[:m]),'multipliers',mod['mul'])
    print('slopes',L[m:].reshape(6,3))
    print('indices',i,'time',time.perf_counter()-t)
    doc=dict(label=key,grid=int(k),step=float(eps),input_json=sha('models/'+key+'.json'),
        spot_um=float(np.linalg.norm(mod['spot'])),materials=desc(i),h=x[25:].reshape(6,3).tolist(),
        lambda_slack=dict(zip([slack_names()[j]for j in mod['act']],mod['mul'].tolist())),
        residual_free=float(np.linalg.norm(L[:m])),unconstrained=float(np.linalg.norm(g[:m])),
        slopes=L[m:].reshape(6,3).tolist(),uncorrected_slopes=g[m:].reshape(6,3).tolist(),spectra=tr)
    np.savez_compressed('models/'+file+'.npz',**mod,i=i)
    save('runs/'+file+'.json',doc)
if __name__=='__main__':main(*sys.argv[1:])
