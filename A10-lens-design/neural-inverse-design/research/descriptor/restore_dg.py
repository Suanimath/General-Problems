"""DG24. Account for failed rays while repairing starts along a Gaussian equivalence class."""
from gauss_map import *
def alternatives(z):
    g=np.argmin(np.linalg.norm(optics(z)[:,None]-catalog()[0][None,:,:],axis=2),axis=1)
    actual(z,g)
    s=np.sign(z[[3,6]])
    for fraction,split in ((.33,None),(0.,np.array([.66,.34])),(0.,np.array([.5,.5]))):
        try:yield group_inverse(z,g,s*.1+fraction*(z[[3,6]]-s*.1),split)
        except ArithmeticError:pass
def can_trace(L,z,e):
    if not L.available(e.packet):return False
    issue=None
    try:
        # Test the exact first optical step, including the selected pivot and defocus box.
        P=Parameterization(z,L.f,L.free,pivot=7)
        x,_=P.decode(P.x0,False)
        _,_,v=e.real(x,False)
        if v['min_forward']<-.2:issue='reversed ray'
    except (ArithmeticError,ValueError) as ex:issue=str(ex)
    L.charge(e.packet,0,dict(stage='initial trace',issue=issue))
    return issue is None
def recover(L,z,which='5c'):
    e=samples(which,5)
    if can_trace(L,z,e):return z
    for u in alternatives(z):
        if not inside(unpack(u,True)):continue
        if can_trace(L,u,e):return u
    return None
def check():
    root=DATA/'DG24';guard=Guard(root)
    records=[]
    for j in range(384):
        s=generate_gauss(26122623,j,pool=45 if j<12 else 107)
        z=s['z']
        L=Bench(Cap(1000,0,2.),guard)
        v=recover(L,z)
        error=max(abs((matrices(v)-matrices(z)).ravel())) if v is not None else None
        records.append(dict(index=j,checks=len(L.log),issue=[r['issue'] for r in L.log],
                 cost=L.checkpoint(),error=error,success=v is not None))
        if j%64==63:save(root/'starts.json',records)
        guard.tick(j+1,384)
    save(root/'starts.json',records)
    print('valid before',sum(r['checks']==1 for r in records),'after',sum(r['success'] for r in records),
          'max matrix difference',max(r['error'] for r in records if r['success']))
    for j in (2,20):
        s=generate_gauss(26122623,j,pool=45 if j<12 else 107)
        z=s['z'];L=Image(Cap(53000,34000,3.),guard,beta=.02)
        x=recover(L,z)
        if x is not None:
            a=initialize(L,x,steps=68,which='5c',unlock=(1,2,3,4,5,6,8,9))
            L.beta=.07;L.lat=.6
            race(L,a,batch=5,firstn=26,after=5,hold=2)
        y=L.finish();y.update(start=z,repaired=x)
        save(root/f'trial_{j}.json',y);show(j,y)
    export(root)
if __name__=='__main__':check()
