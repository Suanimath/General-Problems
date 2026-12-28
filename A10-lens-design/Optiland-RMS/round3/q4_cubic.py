"""Third derivative of an equality-profiled optical value function.
The material tangent lives on the stationary manifold of the Lagrangian.
"""
from q4_pivot import *
def tangent(a):
    M,R,E,_=reduced(a)
    C=a['C'][a['act']]
    N=np.linalg.pinv(C[:,:23].T)@(a['H'][:23]@M)
    assert np.linalg.norm(C@M)<1.e-7
    assert np.linalg.norm(a['H'][:23]@M-C[:,:23].T@N)<1.e-6
    return M,N,R
class Along:
    def __init__(self,a,d,k=14):
        self.M,self.N,self.R=tangent(a)
        self.a=a
        self.T=np.vstack((self.M,self.N))
        self.F=CPU(d,k)
        self.m=a['mul']
        self.base=self.gradient(np.zeros(18))
    def gradient(self,t):
        x=self.a['x'].copy()
        x[free]+=self.M@t/metric[free]
        lam=self.m+self.N@t
        Y,S=self.F(x,44,5)
        J=Y[1+free]/metric[free,None]
        C=S[1+free][:,self.a['act']]/metric[free,None]
        g=2*J@Y[0]-C@lam
        return np.r_[g,-S[0,self.a['act']]]
    def along2(self,t,eps):
        return (self.gradient(t*eps)+self.gradient(-t*eps)-2*self.base)/eps**2
    def tensor(self,eps):
        B=np.zeros((len(self.base),18,18))
        U=np.eye(18)
        h=eps/np.maximum(1.,np.linalg.norm(self.M,axis=0))
        for i in range(18):
            B[:,i,i]=self.along2(U[i],h[i])
            for j in range(i):
                e=U[i]*h[i];f=U[j]*h[j]
                B[:,i,j]=B[:,j,i]=(self.along2(e+f,1.)-self.along2(e-f,1.))/(4*h[i]*h[j])
        return B
    def cubic(self,B):
        val=np.einsum('ij,ikl->jkl',self.T,B)
        sym=(val+val.transpose(1,0,2)+val.transpose(2,1,0))/3.
        return sym,float(np.linalg.norm(val-sym))
    def geometry(self,B):
        a=self.a;n=len(a['act'])
        C=a['C'][a['act'],:23]
        K=np.block([[a['H'][:23,:23],-C.T],[-C,np.zeros((n,n))]])
        Y=np.concatenate([B[:23],B[41:]])
        X=np.linalg.solve(K,-Y.reshape(len(K),-1))
        return X.reshape(len(K),18,18)
def test(tag='q4loc11',source='q4pv3'):
    a=dict(np.load('models/'+tag+'.npz'));d=read('models/'+tag+'.json')
    P=Along(a,d)
    g=P.M.T@a['L']
    i=np.load('models/'+source+'.npz')['I'][0];u=(h[i]-a['x'][25:].reshape(6,3)).ravel()
    offset=a['spot']@a['spot'];v=np.r_[offset,u@g,u@P.R@u/2]
    print('ref',tag,v,'step',np.linalg.norm(P.M@u))
    for eps in (.008,.004,.002,.001,.0005,.00025,.000125,.0000625):
        z=P.along2(u,eps)
        d3=u@P.T.T@z/6
        print(eps,'cubic',d3,'station',np.linalg.norm(z[:23]))
    if tag=='q4loc11':
        for r in read('runs/q4follow3.json')['paths'][0]['paths'][-1]['trials']:
            t=r['t'];c=r['rms']
            q=c*c-v@np.r_[1,t,t*t]
            print('measured',t,'inferred',q/t**3)
def compute(label,tag='q4loc11',eps='0.002',parts='2'):
    a=dict(np.load('models/'+tag+'.npz'));d=read('models/'+tag+'.json')
    P=Along(a,d);B=None
    for j in range(int(parts)):
        step=float(eps)*(.5**j)
        Z=P.tensor(step);V,delta=P.cubic(Z)
        print('step',step,'skew',delta,'norm',np.linalg.norm(V),flush=True)
        if B is not None:
            X=(4*Z-B)/3
            T,r=P.cubic(X)
            print('richardson skew',r,'norm',np.linalg.norm(T),'change',np.linalg.norm(V-T),flush=True)
        else:X=Z;T=V
        B=Z
    W=P.geometry(X)
    np.savez_compressed('models/'+label+'.npz',T=T,W=W,M=P.M,N=P.N,R=P.R,g=P.M.T@a['L'],base=a['spot']@a['spot'],anchor=tag)
    print('shape response norm',np.linalg.norm(W[:23]))
    if tag=='q4loc11':
        y=np.load('models/q4pv3.npz')['I']
        for i in y:
            u=(h[i]-a['x'][25:].reshape(6,3)).ravel()
            print('proposal',desc(i),'cubic',np.einsum('ijk,i,j,k',T,u,u,u)/6,
                   'shape',np.linalg.norm(np.einsum('ijk,j,k->i',W[:23],u,u))*.5)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
