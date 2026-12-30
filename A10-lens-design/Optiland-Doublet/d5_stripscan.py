"""Catalog benchmark: same seeds and real optics after conditional
minimization. The reference anchor only supplies dimensionless targets.
"""
from d5_stripopt import *
import d5_conescan as control
from d5_sizegrid import geometry as geomsize
def make_shape(d,L,ids,method):
    fixed=normalized(d['x'])[0]
    base=np.tile(fixed,(len(L),1))
    f=d['f'];C=np.full(len(L),f*d['x'][1]/100.)
    m=L[:,1,1];n=L[:,0,1]
    n0,m0=d['L'][:,1]
    v0=C*(d['x'][5]*10./(m0*f))
    if method=='fixed':return base,C,v0*m0/m
    if method=='reduced':return base,C,v0
    if method in ('power','bend'):
        F=(n0-1.)/(n-1.)
        base[:,1:]*=F[:,None]
        if method=='power':
            base[:,1]*=n/n0
            base[:,2]*=(m0-1.)/(m-1.)/F**2
        else:base[:,2]/=F
        return base,C*F,v0*F
    if method.startswith('scale'):
        return base,C,v0*float(method[5:])
    if method.startswith('random'):
        seed=int(method[6:]);width=.35
        for j in range(5):
            x=ids.astype(np.uint64)+seed*(7+j)
            x=(x^(x>>np.uint64(30)))*np.uint64(0xbf58476d1ce4e5b9)
            x=(x^(x>>np.uint64(27)))*np.uint64(0x94d049bb133111eb)
            z=(x^(x>>np.uint64(31))).astype(float)/2.**64-.5
            if j==4:v0*=np.exp(z*1.2)
            else:base[:,j]*=np.exp(z*[1.2,.25,.14,2.8][j])
        return base,C,v0
    raise ValueError(method)
def paths(d,L,ids,method):
    shape,plan,*policy=method.split('|')
    f=d['f'];goal,nom=targets(d,policy[0]if policy else 'match')
    R,C,v=make_shape(d,L,ids,shape)
    first=C.copy(),v.copy()
    offset=0.;cap=.099995
    if plan.endswith('n'):
        # Require an actual paraxial separation near the anchor.
        A,P=read_power(prepare(d['L'][None],normalized(d['x'])),d['x'][1]*.01*f,
                d['x'][1]*.1*d['x'][5]/d['L'][1,1])
        offset=float(fc_value(A,P,f)[0]);cap=.005
        plan=plan[:-1]
    kinds=np.zeros(len(L));updated=np.zeros(len(L),int)
    for step in plan:
        axis=step.upper() if step in 'cC'else 'v'
        force=step in 'CV'
        assert step in 'CcVv'
        x,b,j=conditional(L,R,C,v,f,goal,nom,axis,cap,offset,force)
        if axis=='C':C=x
        else:v=x
        kinds=np.where(j>=0,j,kinds)
        updated+=(j>=0).astype(int)
    Y=geometry_cv(L,R,C,v)
    cost,fc=evaluate_cv(L,R,C,v,f,goal,nom)
    gate=np.ones(len(L),bool)
    if plan[-1].isupper():gate=abs(fc-offset)<=cap+2.e-7
    return Y,goal,nom,gate&(updated>0),C,v,kinds,cost,fc
def grid(d,I,ids,method,group,cap,slot=-1):
    style,kind,*more=method.split('|')
    if kind=='baseline':return control.grid(d,I,ids,method,group,cap,slot)
    if style=='anchor':return control.grid(d,I,ids,method,group,cap,slot)
    L=G[I];f=d['f']
    with np.errstate(all='ignore'):
        Y,goal,nom,alive,C,v,j,cost,fc=paths(d,L,ids,method)
        good=viable(Y,I,f)&np.isfinite(Y).all(1)&alive&np.isfinite(cost)
        ix=np.flatnonzero(good)
        X=recover(Y[ix],I[ix],f)
        initial=np.sum((fd.forward(X,I[ix])-goal8(goal,nom,f))**2,1)
        residual=abs(initial-cost[ix])/(1.+cost[ix])
        use=(residual<1.e-7)&np.isfinite(residual)
    ix=ix[use];X=X[use]
    slotv=np.where(X[:,0]>=0.,10,0).astype(np.int32)if slot<0 else np.full(len(ix),slot,np.int32)
    sc=assess0(X,I[ix],slotv,2,4);valid=sc[:,0]<1.e8
    stats=np.array([len(L),int(sum(alive)),int(sum(good)),int(sum(j[ix]==4)),len(X),valid.sum(),
         sum(valid&(sc[:,2]>-1.e-7)),sum(sc[:,0]<.005),sum(valid&(sc[:,1]<.0043))],int)
    meta=np.column_stack([ids[ix],Y[ix,3:5],j[ix],residual[use],C[ix],v[ix],cost[ix],fc[ix]])
    return keep((X,I[ix],slotv,np.full(len(ix),group),sc,meta),cap),stats
def run(tag='d5_stripA',keys='d5_bestApex,mix2',sample='14000',cap='64',seed='19721',
      methods='fixed|baseline,anchor|wide,fixed|c,fixed|C,fixed|CV,fixed|VC,fixed|cv,fixed|CVCn,fixed|cVC|cal0.2,power|CVC,reduced|CVC,random32|CVC,scale0.8|CVC,scale1.2|CVC',
      slot='-1',exclude='1',order='1'):
    prev=charts.grid
    try:
        charts.grid=grid
        charts.run(tag,keys,sample,cap,seed,methods,slot,exclude,order)
    finally:charts.grid=prev
    file=Path('runs/'+tag+'.json')
    data=json.loads(file.read_text())
    data['strip_counts']='Columns two and four for strip modes are prefiltered and selected focus boundary. C,V enforce the physical first-order focus difference, c,v omit that filter. Suffix n requests near-reference focus.'
    file.write_text(json.dumps(data,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
