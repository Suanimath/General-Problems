"""Joint optical designs on the exact paraxial affine plane."""
from d5_rowslinear import *
def linear(A):
    return np.concatenate([A[:,:,1:],-np.ones((len(A),2,1))],axis=2),-A[:,:,0]
def project(A,w,scale=None):
    # Weighted minimum norm correction, and projection sites from
    # the null directions of the affine equations.
    J,b=linear(A)
    res=b-(J@w[:,:,None])[:,:,0]
    D=J if scale is None else J*np.broadcast_to(scale,w.shape)[:,None,:]
    M=D@J.transpose(0,2,1)
    a,b,c,d=M[:,0,0],M[:,0,1],M[:,1,0],M[:,1,1]
    dd=a*d-b*c
    q=np.column_stack([res[:,0]*d-res[:,1]*b,res[:,1]*a-res[:,0]*c])/dd[:,None]
    return w+(q[:,None,:]@D)[:,0,:]
def proposal(d,L,ids,style,kind,nom):
    A,B,r,M=tables(L,nom)
    ref=physical(d['x'],d['L'][None])[0]
    anchor=np.broadcast_to(ref,(len(L),5))
    if style not in ('anchor','base'):
        P=front(d,L,ids,style)
        c1,c2,t=P.T;n=L[:,0,1]
        x=-(n-1.)*c1
        y=(n-1.)*c2*t
        u=x+(n-1.)*c2+x*y
        anchor=np.column_stack([x,u,y,x*y,anchor[:,4]])
    x,u,y,w,p=anchor.T
    if kind=='xu':th=solve_first(A,x,u)
    elif kind in ('project','angle','balanced','power','ratio'):
        weights={'project':None,'angle':[.03,.2,.02,.01],'balanced':[.06,.1,.01,.08],
             'power':[.01,.2,.02,.01],'ratio':[.2,.1,.0006,.03]}[kind]
        th=project(A,anchor[:,1:],weights)
    else:
        i,j=map(int,kind)
        th=pair_system(A,nom,anchor[:,1+i],anchor[:,1+j],(i,j))
    return complete(L,B,r,M,th),th
def grid(d,I,ids,method,group,cap,slot=-1):
    style,kind,*mode=method.split('|')
    if kind=='six':
        a,s=original(d,I,ids,'fixed'if style=='anchor'else style,group,cap,slot)
        return (*a[:-1],np.column_stack([a[-1][:,:5],np.zeros((len(a[0]),4))])),s
    goal,nom=targets(d,mode[0]if mode else 'match')
    L=G[I];f=d['f']
    with np.errstate(all='ignore'):
        Y,th=proposal(d,L,ids,style,kind,nom)
        ok=viable(Y,I,f)&np.isfinite(Y).all(1)
        sel=np.where(ok)[0]
        X=recover(Y[sel],I[sel],f)
        val=spectral_matrices(X,L[sel])[1]
        test=np.max(abs(val-nom),axis=(1,2))
        keep0=(test<1.e-7)&np.isfinite(test)
    X=X[keep0];ix=sel[keep0]
    slotv=np.where(X[:,0]>=0.,10,0).astype(np.int32)if slot<0 else np.full(len(ix),slot,np.int32)
    R=assess0(X,I[ix],slotv,2,4);alive=R[:,0]<1.e8
    stats=np.array([len(I),np.isfinite(Y).all(1).sum(),sum(ok),0,len(X),alive.sum(),
         sum(alive&(R[:,2]>-1.e-7)),sum(R[:,0]<.005),sum(alive&(R[:,1]<.0043))],int)
    meta=np.column_stack([ids[ix],Y[ix,3:5],Y[ix,9],test[keep0],th[ix]])
    return keep((X,I[ix],slotv,np.full(len(ix),group),R,meta),cap),stats
original=charts.grid
def run(tag='d5_linesA',keys='d5_bestApex,mix2',sample='14000',cap='64',seed='19721',
        methods='anchor|six,anchor|xu,anchor|01,anchor|02,anchor|03,anchor|12,anchor|13,anchor|23,anchor|project,anchor|angle,anchor|balanced,anchor|power,anchor|ratio,lens|xu,fixed|xu',
        slot='-1',exclude='1',order='0'):
    prev=charts.grid
    try:
        charts.grid=grid
        charts.run(tag,keys,sample,cap,seed,methods,slot,exclude,order)
    finally:charts.grid=prev
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
