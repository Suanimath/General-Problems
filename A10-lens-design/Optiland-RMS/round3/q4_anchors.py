"""Stationary shape anchors at different stop locations. Use the same nominal reserves."""
from q4_kkt import *
from q4_tune import *
def scale(key='fixed2',baselinekey='fixed2',slot=None):
    x,i,ref=baseline(key)
    d=read('models/'+baselinekey+'.json')
    mode=int(slot if slot is not None else ref.get('slot',11))
    d['slot']=mode
    d['ids']=desc(i)
    return x,i,d
def projected(z,m,reg=0.):
    g=m['L'];act=m['act'];C=m['C'][act,:23];s=m['slack'][act]
    D=m['H'][:23,:23]+np.eye(23)*reg
    T=null_space(C)
    B=T.T@D@T
    mineig=np.linalg.eigvalsh(B)[0]
    if mineig<=0:return None,mineig
    dz=-np.linalg.pinv(C)@s
    dx=dz-T@np.linalg.solve(B,T.T@(g[:23]+D@dz))
    y=z.copy();y[geoid]+=dx/metric[geoid]
    return y,mineig
def shape(key,tag,slot=None,baselinekey='fixed2'):
    x,i,d=scale(key,baselinekey,slot)
    for k,w,steps in [(7,6.,42),(13,55.,56),(14,250.,48),(14,4500.,34)]:
        F=CPU(d,k)
        x,c=tune(x,F,w,steps,damping=1.e-4,it=5)
        if c>.30:raise ValueError('infeasible '+str(c))
    for j in range(5):
        m=exact(x,d,14,1.e-5)
        y,mineig=projected(x,m)
        res=np.linalg.norm(m['L'][:23])
        print(tag,j,desc(i),m['act'],m['mul'],np.linalg.norm(m['spot']),res,mineig)
        if y is None or (res<3e-8 and m['slack'].min()>-1.e-9) or j==4:break
        p=F(y,1,5)
        if p is None or np.linalg.norm(p[0][0])>np.linalg.norm(m['spot'])+1.e-4 or p[1].min()<-1.e-5:break
        x=y
    d.update(z=unpack_fixed(x,i).tolist(),slack=float(m['slack'].min()),proxy_um=float(np.linalg.norm(m['spot'])),
             margin=float(m['slack'].min()),source=key,stationarity=res,shape_min=mineig)
    del m['nonlinear']
    Z=np.linalg.qr(np.column_stack((m['J'],m['spot'])),mode='r')
    m['J']=Z[:,:-1];m['spot']=Z[:,-1]
    np.savez_compressed('models/'+tag+'.npz',**m,i=i)
    save('models/'+tag+'.json',d)
def run():
    for key,tag,s in [('fixed2','q4loc11',11),('stop10','q4loc10',10),('pmk','q4pmk11',11),('psk','q4psk11',11),
        ('pmk','q4pmk10',10),('psk','q4psk10',10),('stop12','q4loc12',12)]:
        shape(key,tag,s)
if __name__=='__main__':
    if len(sys.argv)==1:run()
    else:shape(*sys.argv[1:])
