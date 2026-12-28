"""Coupled off-axis and axial screen in one detector coordinate.
Prefix arrays for two actual surfaces are shared across all catalog pairs.
"""
from r3_conic import *


def skew_src():
    return source()+'\n'+'\n'.join(Path(s).read_text()for s in
                          ('r3_affbox.cu','r3_conic.cu','r3_skewbox.cu'))


@lru_cache(None)
def skewkern():
    src=skew_src()
    mod=cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return [mod.get_function(s)for s in ('conicAxis','conicSkew','conicSolve')]


def indices(nr):
    assert nr in (8,16,32,64,128,256,512,1024)
    if nr<64:
        groups=nr//4
        rings=np.array({2:[6,11],4:[4,7,10,13],8:[2,4,6,7,8,9,11,13]}[groups])
    else:
        groups=16;rings=np.arange(16)
    step=64*groups//nr
    start=(3*rings+np.arange(groups)*4)%step
    result=(64*rings[:,None]+((start[:,None]+np.arange(0,64,step)[None,:])%64)).ravel()
    assert len(result)==len(np.unique(result))==nr
    return result


class Skew(Curve):
    def __init__(self):
        super().__init__()
        self.prefix=cp.asarray(arrays()[[0,1,3,4]])
        nodes,_,angles=pupil()
        self.angles=cp.asarray(angles)
        self.nodes={n:cp.asarray(nodes[indices(n)])for n in [8,16,32,64,128,256,512,1024]}
    def image(self,ids,X,nr=16,fields=1,relax=.002,chunk=2048,diag=False):
        axis,skew,solve=skewkern()
        assert fields in (0,1,2)
        codes=[];rows=[];M=[]
        chunk=min(chunk,max(32,65536//max(1,nr*fields)))
        for j in range(0,len(ids),chunk):
            sl=slice(j,j+chunk)
            p=cp.asarray(self.P[ids[sl]]);n=len(p)
            Y=cp.ascontiguousarray(cp.asarray(X[sl]))
            status=cp.full(n,-99,dtype=cp.int32)
            data=cp.zeros((n,22,2))
            args=(self.tab,self.gl,p,np.int32(n))
            pace(cp)
            axis((n,),(64,),(*args,self.rad,Y,status,np.int32(16),data))
            for k in [2,1][:fields]:
                skew((n,),(64 if nr<=32 else 128,),(*args,self.prefix,self.angles[k],
                        self.nodes[nr],np.int32(nr),Y,status,data,np.float64(relax)))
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
    def regression(self):
        q=np.array([iv.bracket(v).pair()for v in self.ref])
        # Expand sufficiently to include rounding in all optical coordinate transforms.
        x=q[None,:,:].copy()
        result=[]
        for nr,fields in [(16,0),(16,1),(64,2),(1024,2)]:
            ids,X,code,M=self.image(np.array([self.refid]),x,nr,fields,diag=True)
            self.check(ids,X)
            b=self.point[-1]
            T=M[0,0]+2.*b*M[0,15,::-1]+b*b*M[0,20]
            # The axial lower bound weights each squared distance by W^2.
            val=T/self.point[3]**2*2500./9.
            print('center',nr,fields,'energy',val,'max err',M[0,21,1])
            assert np.min(val)>0 and np.max(val)<report(self.key)['score']+1.e-8
            result.append(val.tolist())
        return result


def run(tag='r3skewbox',stride=811,depth=14,method=4,fit=4,field=6,nr=16,up=0,relax=.002):
    t=time.monotonic();dev=Skew();reg=dev.regression()
    raw=np.union1d(np.arange(0,len(dev.P),stride),dev.refid);n=len(raw)
    hist=[];prior=None;cols=None
    for j in range(depth+1):
        if j:
            cols=plan(X,method)
            raw,prior=split(ids,X,cols)
        ids,X,code=dev.launch(raw,prior,cuts=5 if not j else 3,level=3 if j<5 else 5)
        cover=short(code)
        m=0;k=0
        if j>=fit:
            if j>=field:
                m=nr if not up else min(1024,nr*2**min(7,(j-field)//up))
                k=1 if m<=32 else 2
                ids,X,u=dev.image(ids,X,m,k,relax)
            else:ids,X,u=dev.image(ids,X,16,0)
            code[code==0]=u
        hist.append(describe(dev,t,j,ids,X,code,raw,cols))
        hist[-1].update(cover=cover,rays=m,fields=k)
        if j%3==0:print(short(code))
        if len(ids)>max(80000,n*5)or len(ids)>2900000:break
    np.savez_compressed('runs/'+tag+'.npz',ids=ids,pairs=dev.P[ids],boxes=X)
    doc=dict(stride=stride,depth=depth,completed=j,method=method,reference=dev.key,threshold=LIMIT,log=hist,
             start_fit=fit,field=field,nr=nr,up=up,regression=reg,relax=relax,
             device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:9]),*map(float,sys.argv[9:]))

