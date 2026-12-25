"""DG01. Independent, analytic real-ray residuals for the 31x31 lattice.

The reflected full grid and the literal grid differ only by roundoff in
centered rotationally symmetric systems without losses. Positive sparse
rules preserve polynomial moments of the *discrete* grid, not a uniform
disk integral. Only full-grid scores are final.
"""
from base_dg import *
import ctypes as ct
from itertools import product
LIB=ct.CDLL(str(ROOT/'libdg.so'))
nd=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
LIB.six_trace.argtypes=[nd,ct.c_double,nd,ct.c_int,ct.c_int,nd,nd,ct.c_void_p]
LIB.six_trace.restype=ct.c_int

def rows(h,p):
    h=np.deg2rad(np.array(h,dtype=float))
    t=np.repeat(h,len(p))
    return np.ascontiguousarray(np.column_stack([np.tile(p,(len(h),1)),np.sin(t),np.cos(t),np.tan(t)]))
def trace(z,bundle,k,grad,epd=EPD):
    z=np.ascontiguousarray(z,dtype=float)
    require(z.shape==(37,) and k in (0,1,2) and bundle.shape[1]==5,'ray input')
    width=28 if k and grad else 26
    info=np.empty(106+11*width)
    out=np.empty((len(bundle),2,width if grad else 1))
    n=None if k==0 else z[19+6*k:25+6*k].ctypes.data
    status=LIB.six_trace(z,epd,bundle,len(bundle),int(grad),out,info,n)
    if status:raise ArithmeticError('ray event '+str(status))
    require(np.isfinite(out).all(),'invalid ray')
    return out,info

def lattice():
    v=np.arange(-15,16,dtype=int)
    i,j=np.meshgrid(v,v)
    keep=i*i+j*j<=225
    return np.c_[i[keep],j[keep]]
def orbit(p):
    a,b=map(int,p)
    return sorted(set((x*i,y*j) for i,j in ((a,b),(b,a)) for x,y in product([-1,1],repeat=2)))
def moment(p,k):
    # Even powers, plus the exchange of the two Cartesian coordinates.
    x,y=(p*p).T
    return np.array([.5*(x**a*y**(b-a)+x**(b-a)*y**a) for b in range(k+1) for a in range(b//2+1)])

@lru_cache(12)
def reduce_disk(k):
    points=lattice()
    if k==0:return points,np.ones(len(points))/len(points)
    keys,cnt=np.unique(np.sort(abs(points),axis=1),axis=0,return_counts=True)
    w=cnt/len(points);A=moment(keys/15.,k)
    ref=A@w
    use=np.arange(len(keys))
    # Caratheodory reduction along affine null directions. Select the support
    # once, ahead of solving the lens problem. Retain the original nodes.
    while len(use)>len(A):
        sub=use[:len(A)+1]
        _,_,V=np.linalg.svd(A[:,sub],full_matrices=True)
        v=V[-1]
        if v[np.argmax(abs(v))]<0.:v=-v
        t=np.divide(w[sub],v,out=np.full(len(v),np.inf),where=v>0.)
        j=t.argmin()
        w[sub]-=t[j]*v
        w[sub[j]]=0.
        use=np.delete(use,j)
    require(np.max(abs(A@w-ref))<2.e-12 and min(w)>-1.e-14,'moment conservation')
    P=[];W=[]
    for i in use:
        u=orbit(keys[i])
        P.extend(u);W.extend([w[i]/len(u)]*len(u))
    return np.array(P),np.array(W)
def parax(z):
    c=np.zeros(11);c[CURVED]=z[:10]*.01
    n=full_indices(z)[0]
    p=c*np.diff(np.r_[1.,n])
    H=np.eye(2)
    for j,(k,u) in enumerate(zip(p,thickness(z)/n)):
        if j==5:ep=H[0,1]/H[0,0]
        H[1]-=k*H[0]
        if j<10:H[0]+=u*H[1]
    return -1./H[1,0],-H[0,0]/H[1,0],ep

def lambda_columns(Y,info,k):
    z=np.zeros((*Y.shape[:-1],38))
    z[...,:20]=Y[...,:20]
    z[...,20+6*k:26+6*k]=Y[...,20:26]
    if k:z[...,20:26]=Y[...,27:28]*info[46:52]
    return z

class Rule:
    def __init__(self,k=0,full=False,rim=9,fov=FOV,epd=EPD,custom=None):
        self.k=k;self.full=full;self.epd=epd
        h=np.array([0.,.7,1.])*fov
        if custom is None:
            p,w=reduce_disk(k)
            p=p/15.
        else:p,w=custom
        if full:
            axis,u=p,p
            wa,wu=w,w
        else:
            r,ids=np.unique(np.round(np.sum(p*p,axis=1),13),return_inverse=True)
            axis=np.c_[np.sqrt(r),np.zeros(len(r))]
            wa=np.bincount(ids,weights=w)
            keep=p[:,0]>=-1.e-13
            u=p[keep];wu=w[keep]*np.where(abs(u[:,0])<1.e-13,1.,2.)
        self.axis=len(axis)
        self.off=len(u)
        self.weights=np.r_[wa,wu,wu]
        self.sq=np.sqrt(self.weights/9.)[:,None,None]
        self.idx=np.repeat(np.arange(3),[self.axis,self.off,self.off])
        self.bun=np.vstack([rows(h,np.zeros((1,2))),rows(h[:1],axis),rows(h[1:],u)])
        self.main=len(self.bun)
        if rim:
            t=np.linspace(0.,np.pi,rim)
            v=np.c_[np.sin(t),np.cos(t)]
            self.bun=np.vstack([self.bun,rows(h[1:],v),rows([0.],v[:1])])
        self.packet=len(self.bun)*3
        self.small=np.r_[np.arange(3),3+self.axis-1,self.main+np.array([0,rim//2,rim-1,rim,rim+rim//2,2*rim-1])] if rim else None

    def real(self,z,grad=True,probe=None):
        positions=[];clear=[];steps=[];cos=[]
        for k in range(3):
            y,info=trace(z,self.bun,k,grad,self.epd)
            pos=info[106:].reshape(11,-1)
            if grad:
                y=lambda_columns(y,info,k)
                pos=lambda_columns(pos,info,k)
            if probe is not None:probe.capture(k,y)
            positions.append(y[:self.main])
            clear.append(pos)
            steps.append(info[104]);cos.append(info[105])
        clear=np.array(clear);cover=clear[np.argmax(clear[:,:,0],axis=0),np.arange(11)]
        return np.array(positions),cover,dict(efl=info[0],epl=info[26],bfl=info[52],
            dF=info[1:26].copy(),dB=info[53:78].copy(),min_forward=min(steps),min_cos=min(cos))

    def channels(self,Y):
        # X and Y around each wavelength's own chief, as in the original.
        D=Y[:,3:]-Y[:,self.idx]
        R=D*self.sq
        chief=Y[:,:3,:,0]
        ms=np.array([np.sum(R[:,self.idx==j][...,0]**2,axis=(1,2))*9. for j in range(3)]).T
        return R.reshape(-1,Y.shape[-1]),dict(pure=float(np.mean(ms)),rms_um=1000*np.sqrt(ms),chief=chief)

    def polychromatic(self,Y):
        # Relative to the across-line centroid, with mirror or full weights.
        x=Y[:,3:].copy()
        out=[];mu=[]
        for j in range(3):
            k=(self.idx==j);wt=self.weights[k]
            z=np.sum(x[:,k]*wt[None,:,None,None],axis=1)
            if not self.full:z[:,0]=0.
            center=z.mean(axis=0)
            x[:,k]-=center[None,None,:,:]
            mu.append(z[:,:,0])
            out.append(np.sqrt(np.sum(x[:,k][...,0]**2*wt[None,:,None])/3.)*1000.)
        return (x*self.sq).reshape(-1,Y.shape[-1]),dict(poly_um=out,centroid=np.array(mu))

@lru_cache(10)
def rule(k=0,full=False,rim=9,fov=FOV,epd=EPD):return Rule(k,full,rim,fov,epd)

def initial(free=False):
    m=metadata()
    g=np.array(m['ids'])
    x=pack(m['template_free' if free else 'template'],catalog()[0][g])
    if not free:x[18]=parax(x)[1]
    return x,g
def verify():
    root=DATA/'DG01';guard=Guard(root)
    out=[]
    for free in (False,True):
        z,g=initial(free)
        a=read(DATA/f'DG00/original_{int(free)}.json')
        errors=[]
        for k,f in [(0,True),(0,False),(3,False),(4,False),(5,False),(6,False),(7,False)]:
            e=rule(k,f,0)
            Y,clear,info=e.real(z,True)
            R,meta=e.channels(Y)
            P,poly=e.polychromatic(Y)
            v=meta['pure']+(info['efl']-CODE_F)**2
            rec=dict(k=k,full=f,packet=e.packet,x=z,score=v,delta=v-a['F'],moments=0.,
                     **meta,**poly,**info)
            if k:
                x,w=reduce_disk(k)
                rec['moments']=np.max(abs(moment(x/15.,k)@w-moment(lattice()/15.,k).mean(axis=1)))
            if f:
                R0=R.T@R;P0=P.T@P
            rec.update(rel_gn=np.linalg.norm(R.T@R-R0)/np.linalg.norm(R0),rel_poly=np.linalg.norm(P.T@P-P0)/np.linalg.norm(P0))
            print(free,k,f,e.packet,'%.10g'%v,'%.4g'%rec['delta'],'%.3g'%rec['rel_gn'],flush=True)
            errors.append(rec)
            guard.tick(0,2)
        out.append(errors);save(root/'rules.json',out)
        require(max(abs(v['delta']) for v in errors[:2])<1.e-10,'author')
        require(errors[1]['rel_gn']<1.e-11 and errors[1]['rel_poly']<1.e-11,'Jacobian compression')
        guard.tick(1+int(free),2)
if __name__=='__main__':verify()

