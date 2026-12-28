"""A positive quartic predictor from the second-order constrained ray residual.
Augment with the independent stationary-value cubic to test higher-order bias.
"""
from q4_cubic import *
tri=np.triu_indices(18)
def factors(a,d,u,step):
    F=CPU(d,14)
    x=a['x'];M=u['M'];W=u['W'][:23]
    def jac(v):
        X=x.copy();X[free]+=v/metric[free]
        Y,S=F(X,44,5)
        return Y[0].copy(),(Y[1+free]/metric[free,None]).T
    r,J=jac(np.zeros(41));L=J@M
    B=np.zeros((len(r),18,18))
    for k,m in enumerate(M.T):
        t=step/np.linalg.norm(m)
        _,A=jac(m*t);_,C=jac(-m*t)
        B[:,:,k]=((A-C)/(2*t))@M
    return B,r,J,L
def buildc(label,model='q4cubic2',eps='.0004'):
    u=np.load('models/'+model+'.npz')
    anchor=str(u['anchor']);a=dict(np.load('models/'+anchor+'.npz'))
    d=read('models/'+anchor+'.json')
    B,r,J,L=factors(a,d,u,float(eps))
    D,_,_,_=factors(a,d,u,float(eps)*.5)
    B=(4*D-B)/3
    skew=np.linalg.norm(B-B.transpose(0,2,1))
    Y=J[:,:23]@u['W'][:23].reshape(23,-1)
    K=B.reshape(len(r),-1)+Y
    K=K.reshape(len(r),18,18)
    print('skew',skew,'norm',np.linalg.norm(K),'raw',np.linalg.norm(B))
    K=(K+K.transpose(0,2,1))*.5
    s=K[:,tri[0],tri[1]].copy()
    s[:,tri[0]==tri[1]]*=.5
    q=np.linalg.qr(np.column_stack((r,L,s)),mode='r')
    R=2*(L.T@L+np.einsum('n,nij->ij',r,K))
    print('curvature rel err',np.linalg.norm(R-u['R'])/np.linalg.norm(u['R']))
    np.savez_compressed('models/'+label+'.npz',Q=q,source=model,**u)
    if anchor=='q4loc11':
        I=np.load('models/q4pv3.npz')['I']
        g=dict(np.load('models/'+label+'.npz'))
        delta=(h[I]-a['x'][25:].reshape(6,3)).reshape(-1,18)
        print('terms',terms(g,delta))
        stats=[]
        for v in read('runs/q4follow3.json')['paths'][0]['paths'][-1]['trials']:
            t=v['t'];b=terms(g,delta[:1]*t)[0]
            pts=[t,v['rms'],np.sqrt(b[:3].sum()),np.sqrt(b[:4].sum()),np.sqrt(b[:5].sum()),np.sqrt(b[:3].sum()+b[4]+b[5])]
            print('t actual quad cubic cubic+quartic residual',*[round(float(x),8)for x in pts]);stats.append(pts)
        save('runs/'+label+'.json',dict(source=model,skew=skew,norm=np.linalg.norm(K),table=stats))
def features(U):return U[:,tri[0]]*U[:,tri[1]]
def terms(u,U):
    q=u['Q']
    l=U@q[:,1:19].T;k=features(U)@q[:,19:].T
    a=np.full(len(U),u['base'])
    b=U@u['g'];c=((U@u['R'])*U).sum(1)/2
    T=u['T'].reshape(18,-1)
    cube=(U@T).reshape(-1,18,18)
    d=np.einsum('ijk,ij,ik->i',cube,U,U)/6
    e=(k*k).sum(1)
    q3=2*(l*k).sum(1)
    return np.stack((a,b,c,d,e,q3),axis=1)
if __name__=='__main__':buildc(*sys.argv[1:])
