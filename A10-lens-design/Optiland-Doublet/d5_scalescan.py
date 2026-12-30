"""Follow stationary designs over aperture, field and dispersion jointly.
The endpoint is checked on the unmodified physical rays, including the stop.
"""
from d5_scale import *
def move(z,i,s,E,beta=1.,n=6,m=10,steps=100,side=0,loose=0.):
    X=np.atleast_2d(z).astype(float,order='C',copy=True)
    I=np.atleast_2d(i).astype(int);S=np.atleast_1d(s)
    X[:,6]=beta;X[:,7]=E*.5
    d1,Y=batch(X,I,S,n,m,steps,eps=1.e-7,amin=.42,mu=2.5,damp=.004,limit=.6,mode=7)
    X[:,7]=.5
    return X,d1,Y
def physical(x,i,s):
    try:
        p,g,u=ref.trace(x,i,s,12,22)
    except ArithmeticError:return None
    return [float(p@p),float(g.min()),float(u[16])]
def path(start,i,s,values,steps,n=6,m=10):
    rows=[];x=start.copy()
    for E,beta in values:
        X,d,h=move(x,i,s,E,beta,n,m,steps)
        if d[0]>1.e8:break
        x=X[0]
        r,c,t=evaluate(x,i,s,E,beta,10,18)
        rows.append(dict(epsilon=E,beta=beta,score=r@r,slack=c.min(),cost=d[0],calls=int(h[0,30]),
                          physical=physical(x,i,s),z=x.tolist(),A=float(t[16])))
    return rows,x
def scan(tag='d5_scan',base='d5_bestApex',steps='92'):
    z,i,s=load(base)
    out=[];tic=time.monotonic()
    for j,(dx,dy,k) in enumerate([(-1.,0.,20),(.5,0.,14),(0.,-1.,18),(0.,2.,12),(-1.,1.,16),(.3,-.65,14)]):
        go=[(1.+dx*q,1.+dy*q)for q in np.linspace(0.,1.,k+1)]
        a,x=path(z,i,s,go,int(steps))
        b,x=path(x,i,s,go[:len(a)][::-1],int(steps))
        if not a:continue
        result=dict(delta=[dx,dy],outbound=a,returning=b,maximum_hysteresis=max(
            abs(v['score']-u['score'])for v,u in zip(b,reversed(a))) if b else None)
        print('track',j,len(a),len(b),'end',a[-1]['score'],a[-1]['slack'],'return',b[-1]['physical'] if b else None,
              'loop gap',result['maximum_hysteresis'],flush=True)
        out.append(result)
    report0=dict(base=base,elapsed=time.monotonic()-tic,n=6,m=10,steps=int(steps),tracks=out)
    Path('runs/'+tag+'.json').write_text(json.dumps(report0,indent=1)+'\n')
if __name__=='__main__':scan(*sys.argv[1:])

