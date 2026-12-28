"""Direct bounds for both rear faces. Grouped, directed-rounding
evaluation of point pairs in the actual off-axis quadrature."""
from r3_skewbox import *


def replace(text,p,q):
    assert text.count(p)==1,p
    return text.replace(p,q)


def folded_source(tight=1):
    aff=Path('r3_affbox.cu').read_text()
    # hW X = ... ; recover the missing factor (1/W)^2 in the axial
    # lower bound, where the whole interval gives |W| bounded away from 1.
    aff=replace(aff,'weight=I((I(rad[3*ring+2])*rho*sq(lim)).a);',
        '''I ww=rho*sq(lim),wmax=I(1.)-ww;
        weight=I((I(rad[3*ring+2])*ww).a);
        if(wmax.b>0.&&wmax.b<1.)weight=I((weight/I(wmax.b)).a);''')
    gram=Path('r3_conic.cu').read_text()
    if tight:
        gram=replace(gram,'struct Conic {','struct Conic {\n'+Path('r3_tighten.cu').read_text())
        gram=replace(gram,'return true;\n    }\n};\n// Rows','return sharpen(f,rhs,weights);\n    }\n};\n// Rows')
        gram=replace(gram,'sym(limit/root(w))','sym(p.limit/root(w))')
    skew=Path('r3_skewbox.cu').read_text().split('extern ')[0]
    skew=replace(skew,'I(node[0]),Y=I(6.25)*I(node[1])','loadI(node),Y=I(6.25)*loadI(node+2)')
    return '\n'.join((source(),aff,gram,skew,Path('r3_fold.cu').read_text()))


@lru_cache(None)
def folded_kernel(tight):
    mod=cp.RawModule(code=folded_source(tight),options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return [mod.get_function(s)for s in ('conicAxis','foldImage','foldAccum','conicSolve')]


def pair_nodes():
    p=pupil()[0];a=np.arange(-16,17)
    i=(64*np.arange(16)[:,None]+(a%64)[None,:]).ravel()
    j=(64*np.arange(16)[:,None]+((32-a)%64)[None,:]).ravel()
    same=(i==j);assert np.array_equal(np.sort(np.r_[i,j[~same]]),np.arange(len(p)))
    x,y,w=p[i].T;u,v,e=p[j].T
    assert np.array_equal(w,e)
    assert max(np.max(abs(x[~same]+u[~same])),np.max(abs(y-v)))<2.e-15
    # Self-pairs retain only the actual y component, with x bounded by
    # its own exact input. The y row still depends on the small x input.
    u=np.where(same,x,-u)
    return np.column_stack((np.minimum(x,u),np.maximum(x,u),np.minimum(y,v),np.maximum(y,v),
                            np.where(same,w,w*2.),np.where(same,0.,1.))).reshape(16,33,6)


def selected(nr,kind=0):
    p=pair_nodes()
    assert nr in (8,16,32,64,128,256,512,1024)
    if nr==1024:return p.reshape(-1,6)
    # Stratify in both angle and radius. Every selected pair contributes
    # at most the weight of its own nodes. No rescaling by population.
    rings=min(16,nr//2)
    if rings<16:
        r=np.array({4:[4,7,10,13],8:[2,4,6,7,8,9,11,13]}[rings])
    else:r=np.arange(rings)
    per=nr//(2*rings)
    step=32//per
    a=(np.arange(rings)*13+3)%step
    ang=np.minimum(31,1+a[:,None]+step*np.arange(per)[None,:])
    if kind==1:
        rings=min(12,nr//2)
        r=np.arange(2,2+rings) if rings==12 else r
        per=nr//(2*rings)
        ang=1+np.floor(31*((np.arange(per)[None,:]+((np.arange(rings)[:,None]*.381966+.2)%1))/per)).astype(int)
    idx=(33*r[:,None]+ang).ravel()
    assert np.unique(idx).size==len(idx)
    return p.reshape(-1,6)[idx]


class Fold(Skew):
    def __init__(self,tight=1,order=0,block=64,tile=1):
        super().__init__()
        assert block in (32,64,128)
        self.tight=tight;self.block=block;self.tile=tile
        self.nodes={n:cp.asarray(selected(n,order))for n in self.nodes}
    def image(self,ids,X,nr=16,fields=1,relax=.002,chunk=8192,diag=False):
        axis,skew,accum,solve=folded_kernel(self.tight)
        assert fields in (0,1,2)
        codes=[];rows=[];M=[]
        actual=len(self.nodes[nr])
        block=self.block
        if self.tile==0:tiles=1
        else:tiles=max(1,(3*actual+block*self.tile-1)//(block*self.tile))
        chunk=min(chunk,max(128,131072//max(1,actual*fields)))
        for j in range(0,len(ids),chunk):
            sl=slice(j,j+chunk)
            p=cp.asarray(self.P[ids[sl]]);n=len(p)
            Y=cp.ascontiguousarray(cp.asarray(X[sl]))
            status=cp.full(n,-99,dtype=cp.int32)
            data=cp.zeros((n,22,2))
            tmp=cp.empty((n,tiles,29,2));fault=cp.full((n,tiles),-99,dtype=cp.int32)
            args=(self.tab,self.gl,p,np.int32(n))
            pace(cp)
            axis((n,),(64,),(*args,self.rad,Y,status,np.int32(16),data))
            for k in [2,1][:fields]:
                skew((n,tiles),(block,),(*args,self.prefix,self.angles[k],self.nodes[nr],np.int32(actual),
                     Y,status,tmp,fault,np.float64(relax)))
                accum((n,),(32,),(np.int32(n),np.int32(tiles),status,data,tmp,fault))
            solve(((n+63)//64,),(64,),(*args,Y,status,data))
            code=status.get()
            if np.min(code)<0:raise ArithmeticError((short(code),ids[sl][code<0][:6]))
            codes.append(code)
            if not np.all(code):rows.append(Y[code==0].get())
            if diag:M.append(data.get())
        u=np.concatenate(codes);q=np.concatenate(rows)if rows else np.empty((0,5,2))
        ref=X[u==0]
        assert np.all(q[:,:,0]<=q[:,:,1]) and np.all(q[:,:,0]>=ref[:,:,0]) and np.all(q[:,:,1]<=ref[:,:,1])
        return (ids[u==0],q,u,np.concatenate(M))if diag else (ids[u==0],q,u)



def optical_axis(X,kind=4):
    if kind<=7:return plan(X,kind)
    w=(X[:,:4,1]-X[:,:4,0]);mid=X.mean(axis=-1)
    # Normalise each coordinate by the width that gives comparable
    # second-order remainder in the exit map.
    shape={8:[.004,.003,4.,.2],9:[.010,.0025,2.8,.15],
           10:[.007,.002,2.,.07],11:[.004,.002,1.,.08],
           12:[.006,.0025,1.25,.10],13:[.009,.004,2.,.10],
           14:[.005,.002,1.5,.08]}[kind]
    W=w/np.array(shape)
    if kind in (10,11,14):
        W[:,3]/=np.clip(mid[:,3]/.025,.1,8.)**(.65 if kind!=14 else 1.)
    return np.argmax(W,axis=1)


def level(j,field=6,up=2,style=0):
    if j<4:return 0,0
    if j<field:return 16,0
    m=min(1024,16*2**min(6,(j-field)//up))
    fields=1 if m<=32 else 2
    if style==1:fields=1 if m<=256 else 2
    if style==2:fields=1 if m<=64 else 2
    if style==3:fields=2
    return m,fields


def run(tag='r3fold',stride=811,depth=24,kind=4,field=6,up=2,tight=1,order=0,block=64,tile=1,
        style=0,relax=.002):
    t=time.monotonic();dev=Fold(tight,order,block,tile);reg=dev.regression()
    assert abs(reg[-1][0]-report(dev.key)['score'])<2.e-9
    raw=np.union1d(np.arange(0,len(dev.P),stride),dev.refid);n=len(raw)
    prior=None;cols=None;hist=[];start=time.monotonic()
    for j in range(depth+1):
        if j:
            cols=optical_axis(X,kind)
            raw,prior=split(ids,X,cols)
        ids,X,code=dev.launch(raw,prior,cuts=5 if not j else 3,level=3 if j<5 else 5)
        cover=short(code)
        m,k=level(j,field,up,style)
        if m:
            ids,X,u=dev.image(ids,X,m,k,relax)
            code[code==0]=u
        hist.append(describe(dev,start,j,ids,X,code,raw,cols))
        hist[-1].update(cover=cover,rays=m,fields=k)
        if len(ids)>max(80000,n*6)or len(ids)>2600000:break
    np.savez_compressed('runs/'+tag+'.npz',ids=ids,pairs=dev.P[ids],boxes=X)
    doc=dict(stride=stride,depth=depth,completed=j,method=kind,reference=dev.key,threshold=LIMIT,log=hist,
             block=block,tile=tile,order=order,tight=tight,style=style,field=field,up=up,
             regression=reg,relax=relax,initialization=start-t,
             device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:12]),*map(float,sys.argv[12:]))

