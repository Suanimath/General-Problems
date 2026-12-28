"""Pupil relocation, power-preserving bending and its coupling to catalogues.

A virtual weighted stop diagnoses the source of possible gain. No such model
is eligible. A physical spherical stop is held at alternative curvatures, with
or without material exchanges, before releasing all shape variables.
"""
from f4_trisurf import *
from scipy.optimize import minimize_scalar
FIXED=np.array(PRIMARY[:6])
HARD=[(6,16,80.,.015,28),(8,20,3.e4,.005,29),(11,30,2.e7,.001,34)]
def anchor_row(i):
    return np.eye(N)[i-1]
def pressure(b,x,alpha,h,idx=FIXED):
    v,g,c,A,H=b.values(x,(16,64),alpha)
    lam=multipliers(g[:23],A[idx,:23]).astype(float)
    p=b.values(x,(16,64),alpha+h);m=b.values(x,(16,64),alpha-h)
    dv=(p[0]-m[0])/(2*h)
    dc=(p[2]-m[2])/(2*h)
    return dict(contacts=[b.names[i]for i in idx],multipliers=plain(lam),sample=float(v),
                partial=float(dv),envelope=float(dv-lam@dc[idx]),
                primal=vmax(c[idx]),dual=vmax(g[:23]-lam@A[idx,:23]))
def virtual(label='f4virtual'):
    b=Branch(read('f4c'),4);x=b.origin
    raw=pressure(b,x,0.,1.e-4)
    checks=pressure(b,x,0.,2.e-5)
    print('virtual sensitivity',raw,'check',checks['envelope'],flush=True)
    rows=[];ys=[]
    V=[(6,14,30.,.02,28),(9,24,2.e4,.002,28),(12,32,5.e7,.001,38)]
    def f(a):
        i=np.argmin(abs(np.array([r['blend']for r in rows])-a))if rows else None
        y=optimize(b,ys[i]if rows else x,a,V)
        p=details(b,y,(16,64),a)
        print('virtual',a,short(p),flush=True)
        ys.append(y);rows.append(dict(blend=float(a),details=p))
        return p['rms']
    opt=minimize_scalar(f,bounds=(0.,.23),method='bounded',options={'xatol':1.e-5})
    j=min(range(len(rows)),key=lambda i:rows[i]['details']['rms'])
    slope=pressure(b,ys[j],rows[j]['blend'],2.e-5)
    print('auxiliary optimum',opt.x,opt.fun,'envelope',slope['envelope'],flush=True)
    write(label,dict(physical=False,at_zero=raw,retest=checks,minimum=j,minimum_kkt=slope,
                     records=rows,evals=b.count))
    np.savez('runs/'+label+'.npz',x=np.stack(ys))
def block_move(x,g,k,delta):
    y=x.copy()
    y[k]+=delta;y[k+1]+=delta*(g[k//2,1]-1.)/(g[k//2+1,1]-1.)
    p,l,w=system(x,g);a,d,u=system(y,g)
    return y,dict(power=float(a[k]+a[k+1]-p[k]-p[k+1]),
                  local=vmax(matrix(a,d,k,k+1)-matrix(p,l,k,k+1)),
                  full=vmax(matrix(a,d)-matrix(p,l)),petzval=float(a@u-p@w))
def shape(key='f4c',label='f4bend',faces='5,7'):
    b,x=geometry(key);b.origin=x.copy()
    values=[];rows=[]
    for k in map(int,faces.split(',')):
        for sign in [-1,1]:
            seed=x.copy()
            for j,r in enumerate([.035,.10,.2,.34,.52,.8,1.15,1.55,2.05,2.75,3.5,4.5,5.8,7.,8.3,10.]):
                delta=sign*r
                if abs(x[k]+delta)>13.:break
                z,checks=block_move(x,b.glass,k,delta)
                raw=details(b,z,(7,14))
                u=anchor_row(k)
                h=delta/sc[k-1]
                a=optimize(b,seed,1.,HARD,(u,h,2400.))
                if a is None:break
                p=details(b,a,(16,64))
                if p['status']!='ok':break
                lam=float((h-u@position(a,x))*2400.)
                row=dict(face=k,demand=delta,actual=float(a[k]-x[k]),tests=checks,
                         transported=raw,profile=p,slope=lam)
                seed=a.copy();end=a.copy()
                if j in (3,6,8,11,14) and p['margin']>-.005:
                    y,rep=trial(b,a)
                    end=y;row['release']=rep
                rows.append(row);values.append(np.stack((a,end)))
                print(k,delta,'transport',short(raw),'fixed',short(p),'p',lam,
                      'free',short(row['release'])if 'release'in row else '',flush=True)
                if abs(row['actual']-delta)>.005 or p['rms']>.90 or p['margin']<-.02:break
            np.savez('runs/'+label+'.npz',x=np.array(values))
            write(label,dict(key=key,records=rows,evals=b.count))
if __name__=='__main__' and sys.argv[1]in ('virtual','shape'):
    dict(virtual=virtual,shape=shape)[sys.argv[1]](*sys.argv[2:])
