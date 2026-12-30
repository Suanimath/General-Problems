"""Evaluate signed-axis proposals with the real catalog, actual
sphere tracing, and a common sensor. Counts of proxy steps and optical
continuation are separate. Sorted formal keys match d5_multiband.py."""
from d5_subsets import *
import d5_backscan as old
orders={
    'axis':('u','H','T','W','K','A'),
    'back':('WKA','KA','K','A','W','WKA'),
    'joint':('WKA','HT','uHW','HTWKA','KA','u'),
    'areas':('HW','TK','uHTW','H','uWK','A'),
    'wide':('uHTWKA','uHTWK','HTWKA','uHWKA','WKA','u'),
    'skew':('HTWKA','uW','KA','uHW','HT','WKA'),
    'none':(),
}
def shape6(d,L,ids,shape):
    b=d['L'][None,:,:]
    a=encode(d['x'],b)[0];Y=np.tile(a,(len(L),1))
    if shape=='anchor':return Y
    if shape=='refract':
        P=front(d,L,ids,'fixed')
        s=inputs(L,P)
        u=s[:,3];h=s[:,2]
        Y[:,0]=u;Y[:,1]=u*h;Y[:,2]=P[:,2]*u
        Y[:,3]=Y[:,1]+(a[3]-a[1])*(u/a[0])**2
        Y[:,4]=a[4]*(u/a[0])*b[0,1,1]/L[:,1,1]
        Y[:,6]=u/d['f']
        return Y
    if shape.startswith('offset'):
        j=ids.astype(np.uint64)
        s=int(shape[6:])
        def jitter(t):
            v=(j+(t+3)*s)*np.uint64(0x9e3779b97f4a7c15)
            v=(v^(v>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
            v=(v^(v>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
            return (v^(v>>np.uint64(31))).astype(float)/2.**64-.5
        Y[:,0]*=np.exp(.44*jitter(0));Y[:,1]*=np.exp(.36*jitter(1));Y[:,2]*=np.exp(.75*jitter(2))
        Y[:,3]=Y[:,1]+(a[3]-a[1])*np.exp(3.*jitter(3))
        Y[:,4]*=np.exp(1.1*jitter(4));Y[:,5]*=np.exp(.36*jitter(5));Y[:,6]=Y[:,0]/d['f']
        return Y
    raise ValueError(shape)
def cone_proposal(d,L,ids,shape,plan,policy):
    Y=shape6(d,L,ids,shape)
    goal,nom=targets(d,policy);f=d['f'];orig=Y.copy()
    sign=np.sign(Y[:,[1,3,5]]);order=np.sign(Y[:,0])
    ok=np.all(margins(Y,L,f,sign,order)>=-1.e-10,axis=1)
    a=ok&(np.min(abs(Y[:,:6]),1)>1.e-7)
    k=np.flatnonzero(a);P=Y[k].copy()
    steps=plan.split(':')
    for stage in steps:
        if stage in orders:directions=orders[stage]
        elif stage=='multi':directions=list(bands())
        else:directions=stage.split('-')
        for key in directions:
            P=best6(P,L[k],f,key,goal,nom,sign[k],order[k])
    Y[k]=P
    R=recover0(Y,L)
    before=amplitudes6(orig,L,f,goal,nom);after=amplitudes6(Y,L,f,goal,nom)
    cost=np.sum(after**2,axis=1);ref=np.sum(before**2,axis=1)
    assert not np.any((cost>ref*(1.+1.e-8)+1.e-12)&a)
    slack=np.min(margins(Y,L,f,sign,order),1)
    return R,ref,cost,a&(slack>=-1.e-9),Y,goal,nom
def grid(d,I,ids,method,group,cap,slot=-1):
    shape,plan,*how=method.split('|')
    if shape=='fixed':return old.grid(d,I,ids,method,group,cap,slot)
    f=d['f'];L=G[I]
    with np.errstate(all='ignore'):
        R,ref,cost,a,Y,goal,nom=cone_proposal(d,L,ids,shape,plan,how[0]if how else 'match')
        ok=viable(R,I,f)&np.isfinite(R).all(1)&a&np.isfinite(cost)
        choose=np.flatnonzero(ok)
        X=decode(Y[choose],L[choose])
        truth=fd.forward(X,I[choose])-goal8(goal,nom,f)
        error=abs(np.sum(truth**2,1)-cost[choose])/(1.+cost[choose])
        keep0=np.isfinite(error)&(error<1.e-7)
    ix=choose[keep0];X=X[keep0]
    slotv=np.where(X[:,0]>=0.,10,0).astype(np.int32)if slot<0 else np.full(len(ix),slot,np.int32)
    sc=assess0(X,I[ix],slotv,2,4);alive=sc[:,0]<1.e8
    stats=np.array([len(I),int(a.sum()),int(ok.sum()),0,len(ix),alive.sum(),
         sum(alive&(sc[:,2]>-1.e-7)),sum(sc[:,0]<.005),sum(alive&(sc[:,1]<.0043))],int)
    meta=np.column_stack([ids[ix],R[ix,3:5],np.zeros(len(ix)),error[keep0],R[ix,1],R[ix,9],ref[ix],cost[ix]])
    return keep((X,I[ix],slotv,np.full(len(ix),group),sc,meta),cap),stats
def run(tag='d5_conePilot',keys='d5_bestApex,mix2',sample='2048',cap='48',seed='19721',
        methods='fixed|baseline,anchor|none,anchor|axis,anchor|joint,anchor|areas,anchor|back,anchor|skew,anchor|wide,anchor|joint:axis,anchor|joint:axis|cal0.2,refract|joint:axis,offset123|joint:axis',
        slot='-1',exclude='1',order='0'):
    prev=charts.grid
    try:
        charts.grid=grid
        charts.run(tag,keys,sample,cap,seed,methods,slot,exclude,order)
    finally:charts.grid=prev
    file=Path('runs/'+tag+'.json')
    cfg=json.loads(file.read_text())
    cfg['cone_counts']='Second count means valid first-order inputs. Fourth unused. Proposal costs exclude root search and ranking.'
    file.write_text(json.dumps(cfg,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
