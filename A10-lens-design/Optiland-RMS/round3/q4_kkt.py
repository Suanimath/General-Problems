"""Second variation of the constrained glass objective using the ray adjoint."""
from q4_lagrange import *
from q4_cpu import CPU

def exact(model,d,k,step):
    x=model.copy()
    F=CPU(d,k)
    def grad(x):
        y,s=F(np.ascontiguousarray(x),44,5)
        return y[0].copy(),s[0].copy(),(y[1:][free]/metric[free,None]).T,(s[1:][free]/metric[free,None]).T
    r,s,J,C=grad(x)
    act=np.where(s<2e-6)[0]
    m=len(geoid)
    g=2*J.T@r
    mul,err=nnls(C[act,:m].T,g[:m])
    L=g-C[act].T@mul
    def lag(z):
        _,__,B,T=grad(z)
        return 2*(B-J).T@r-(T[act]-C[act]).T@mul
    A=np.stack([(lag(x+u)-lag(x-u))/(2*step) for u in np.eye(43)[free]*(step/metric[free,None])])
    asym=np.linalg.norm(A-A.T);A=(A+A.T)/2
    print('adjoint symmetry residue',asym,'norm',np.linalg.norm(A),'stationarity',err)
    return dict(x=x,spot=r,slack=s,J=J,C=C,act=act,mul=mul,L=L,nonlinear=A,H=2*J.T@J+A)
def compare(key='fixed2',name='q4exact'):
    x,i,d=baseline(key)
    data=[];summary=[]
    for k,step in [(13,1.e-5),(14,2.e-5),(14,1.e-5),(14,5.e-6),(14,2.5e-6)]:
        a=exact(x,d,k,step)
        M,R,E,RG=reduced(a)
        w=np.linalg.eigvalsh(R)
        K=R-data[-1][1]if data else 0.*R
        print(k,step,'min shape',E[0],'min glass',w[:5],'delta',np.linalg.norm(K,ord=2))
        summary.append(dict(k=k,step=step,spectrum=w.tolist(),shape_spectrum=E.tolist(),delta=float(np.linalg.norm(K,ord=2))))
        data.append((a,R))
    m=len(geoid)
    a=data[-1][0];a['nonlinear']=(4*a['nonlinear']-data[-2][0]['nonlinear'])/3
    a['H']=2*a['J'].T@a['J']+a['nonlinear']
    M,R,E,RG=reduced(a)
    w,U=np.linalg.eigh(R)
    doc=dict(label=key,grid=14,checks=summary,source=sha('models/'+key+'.json'),
             multiplier={slack_names()[j]:v for j,v in zip(a['act'],a['mul'].tolist())},
             spot_um=float(np.linalg.norm(a['spot'])),residual=np.linalg.norm(a['L'][:m]),
             shape_spectrum=E.tolist(),reduced_spectrum=w.tolist(),direction=(M@U[:,0]).tolist(),
             gradients=(M.T@a['L']).reshape(6,3).tolist(),
             gn_spectrum=np.linalg.eigvalsh(reduced(a,kind='gn')[1]).tolist())
    print('summary',doc['spot_um'],doc['residual'],doc['multiplier'],'min',w[0])
    np.savez_compressed('models/'+name+'.npz',**a,i=i)
    save('runs/'+name+'.json',doc)
if __name__=='__main__':compare(*sys.argv[1:])
