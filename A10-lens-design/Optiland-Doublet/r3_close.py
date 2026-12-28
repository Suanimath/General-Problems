"""Independent CPU end stage. Use local exact charts, interval rim tracing
and an axial subset bound with a common detector. Never call optimize()."""
from r3_resolve import *
from r3_glass import pupil


def nonzero(v):return (v.l>0.)|(v.h<0.)
def positive(v):return v.l>0.
def choose(mask,v,fixed=0.):
    return Interval(np.where(mask,v.l,fixed),np.where(mask,v.h,fixed))


def regular(p,c,coeff,sign,f,idx,xx):
    tags,parts=gate(p,c,coeff,sign,f,idx,xx,details=True)
    X,r,M,H,J,E,Z,T,B,Y,C,V=parts
    ok=(tags==0)&(r.l>0.)&nonzero(E)&nonzero(T)&nonzero(Y)&nonzero(C)
    ok&=nonzero(M)|nonzero(B*T-r*Z*Y)
    w=np.flatnonzero(ok)
    if not len(w):return tags,w,None
    x,h,m,_,j,e,z,t,b,y,d,v=[q[w]for q in parts]
    vals=[d/(v*f),b*t/(v*f),h*z/(x*e*f),j/(x*f),x*e*y.square()*f/(t*d),x*m*e*f/(h*t),f*x/h]
    return tags,w,vals


def trace(lengths,n,m,X,Y,l,v,w):
    c=lengths[:4];t=lengths[4:]+[box(74.)]
    indices=(box(1.),n,box(1.),m,box(1.))
    invalid=np.zeros(np.broadcast_shapes(n.l.shape,X.l.shape,Y.l.shape),dtype=np.int16)
    fit=np.ones_like(invalid,dtype=bool)
    def decide(code,z):
        nonlocal fit,invalid
        invalid=np.where(fit&(z.h<0.),code,invalid)
        fit&=z.l>0.
        return choose(fit,z,1.)
    for j in range(4):
        nu=indices[j]/indices[j+1]
        rho=X.square()+Y.square()
        b=w-c[j]*(X*l+Y*v)
        disc=b.square()-c[j].square()*rho
        fit&=b.l>0.
        inc=decide(11,disc).root()
        dist=c[j]*rho/choose(fit,b+inc,1.)
        x=choose(fit,X+l*dist);y=choose(fit,Y+v*dist);h=choose(fit,w*dist)
        other=1.-c[j^1].square()*(x.square()+y.square())
        # No inference from a lower bound <=0. It is safe to keep tracing
        # because exceeding the other face would itself violate the rules.
        invalid=np.where(fit&(other.h<0.),12,invalid)
        fit&=other.h>=0.
        tr=1.-nu.square()*(1.-disc)
        K=decide(13,tr).root()-nu*inc
        l=choose(fit,nu*l-K*c[j]*x);v=choose(fit,nu*v-K*c[j]*y)
        w=decide(14,nu*w+K*(1.-c[j]*h))
        z=(t[j]-h)/w
        X=choose(fit,x+l*z);Y=choose(fit,y+v*z)
    return invalid,fit,X,l/w


def stage(ids,geometry,rad,theta,rim,limit):
    tab=G[ids]
    n,m=box(tab[:,0]),box(tab[:,1])
    result=np.zeros(len(ids),np.int16)
    for k,sign in ((0,64),(2,64),(0,192),(1,64)):
        a,b=rim[sign]
        code,_,_,_=trace(geometry,n[:,k],m[:,k],6.25*box(a),6.25*box(b),
                  box(0.),Interval(*theta[2,0]),Interval(*theta[2,1]))
        result[result==0]=code[result==0]
    left=np.flatnonzero(result==0)
    if len(left):
        vals=[x[left,None,None] for x in geometry]
        rays=Interval(rad[None,None,:,0],rad[None,None,:,1])
        tags,good,x,u=trace(vals,n[left,:,None],m[left,:,None],rays,box(0.),
                  box(0.),box(0.),box(1.))
        case=np.max(tags,axis=(1,2))
        wt=box(rad[None,None,:,2])
        X=choose(good,x);U=choose(good,u)
        def add(q):
            while q.l.shape[2]>1:q=q[:,:,::2]+q[:,:,1::2]
            return q[:,0,0]+q[:,1,0]+q[:,2,0]
        A=add(wt*X.square());B=add(wt*X*U);C=add(wt*U.square())
        valid=C.l>0.
        ok=(case==0)&valid&(((A-B.square()/choose(valid,C,1.))*2500./9.).l>limit)
        case[ok]=16
        result[left]=case
    return result


def run(key,depth=12):
    tic=time.monotonic()
    src=np.load('runs/r3'+key+'_resolve.npz')
    p,c,coef,i,x=[src[k]for k in ('p','centre','coef','groups','boxes')]
    tab=np.load('runs/r3_'+key+'_inputs.npz')
    assert np.array_equal(unique,tab['unique'])
    order=tab['ab'];f=Interval(*tab['f'])
    sign=2.*(order[p[:,0]]>order[p[:,1]])-1.
    rim=np.load('runs/r3_pupil.npz')['rim']
    _,rad,theta=pupil()
    limit=.00430065
    rows=[]
    for j in range(depth+1):
        if not len(i):break
        if j:
            m=x.mean(axis=1)
            x=np.vstack((np.column_stack((x[:,0],m)),np.column_stack((m,x[:,1]))));i=np.tile(i,2)
        outcome=[]
        for a in range(0,len(i),768):
            h=slice(a,a+768)
            tags,loc,geom=regular(p,c,coef,sign,f,i[h],x[h])
            if len(loc):tags[loc]=stage(unique[p[i[h][loc]]],geom,rad,theta,rim,limit)
            outcome.append(tags)
        codes=np.concatenate(outcome)
        keep=codes==0
        i,x=i[keep],x[keep]
        n=len(np.unique(p[i],axis=0))
        rows.append([j,len(i),n,np.bincount(codes,minlength=17).tolist()])
        print(*rows[-1],round(time.monotonic()-tic,1))
        if len(i)>32000:break
    path='runs/r3'+key+'_close'
    np.savez_compressed(path+'.npz',pairs=p[i],boxes=x,groups=i)
    desc=dict(key=key,original_intervals=len(src['groups']),left=len(i),details=rows,
        names=[[names[unique[j]]for j in v]for v in np.unique(p[i],axis=0)],seconds=time.monotonic()-tic)
    Path(path+'.json').write_text(json.dumps(desc,indent=2)+'\n')


if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
