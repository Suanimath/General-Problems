"""Couple axial finite rays by a matrix bound in 4 variables after
projection off one common physical sensor. No off-axis merit in this step.
"""
from r3_hinge import *


@lru_cache(None)
def conic():
    src=source()+'\n'+Path('r3_affbox.cu').read_text()+'\n'+Path('r3_conic.cu').read_text()
    mod=cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return mod.get_function('conicAxis'),mod.get_function('conicSolve')


class Curve(Hinge):
    def fit(self,ids,X,nr=16,chunk=8192):
        proj,solve=conic()
        codes=[];rows=[]
        assert 1<=nr<=16
        for j in range(0,len(ids),chunk):
            sl=slice(j,j+chunk)
            p=cp.asarray(self.P[ids[sl]]);n=len(p)
            Y=cp.ascontiguousarray(cp.asarray(X[sl]))
            status=cp.full(n,-99,dtype=cp.int32)
            data=cp.zeros((n,22,2))
            pace(cp)
            args=(self.tab,self.gl,p,np.int32(n))
            proj((n,),(32 if nr<=10 else 64,),(*args,self.rad,Y,status,np.int32(nr),data))
            solve(((n+63)//64,),(64,),(*args,Y,status,data))
            code=status.get()
            if np.min(code)<0:raise ArithmeticError((short(code),ids[sl][code<0][:6]))
            codes.append(code)
            if not np.all(code):rows.append(Y[code==0].get())
        u=np.concatenate(codes);q=np.concatenate(rows)
        assert np.all(q[:,:,0]<=q[:,:,1])
        ref=X[u==0]
        assert np.all(q[:,:,0]>=ref[:,:,0]) and np.all(q[:,:,1]<=ref[:,:,1])
        return ids[u==0],q,u


def plan(X,kind):
    w=X[:,:4,1]-X[:,:4,0]
    if kind<=3:return choose(X,kind)
    if kind==4:return np.argmax(w/[.007,.002,2.,.07],axis=1)
    if kind==5:return np.argmax(w/[.006,.001,1.,.1],axis=1)
    if kind==6:return np.argmax(w/[.008,.003,1.8,.1],axis=1)
    if kind==7:return np.argmax(w/[.002,.002,2.,.1],axis=1)
    raise ValueError(kind)


def run(tag='r3conic',stride=811,depth=14,method=4,start_fit=4,steps=1,nr=16):
    t=time.monotonic();dev=Curve()
    raw=np.union1d(np.arange(0,len(dev.P),stride),dev.refid);n=len(raw)
    hist=[];out={}
    prior=None;cols=None
    for j in range(depth+1):
        if j:
            cols=plan(X,method)
            raw,prior=split(ids,X,cols)
        ids,X,code=dev.launch(raw,prior,cuts=5 if j==0 else 3,level=3 if j<5 else 5)
        cover=short(code)
        if j>=start_fit:
            for k in range(steps):
                ids,X,u=dev.fit(ids,X,nr)
                code[code==0]=u
        hist.append(describe(dev,t,j,ids,X,code,raw,cols))
        hist[-1].update(cover=cover)
        if j%3==0:print(short(code))
        if len(ids)>max(100000,n*5)or len(ids)>3100000:break
    np.savez_compressed('runs/'+tag+'.npz',ids=ids,pairs=dev.P[ids],boxes=X)
    doc=dict(stride=stride,depth=depth,completed=j,method=method,reference=dev.key,threshold=LIMIT,log=hist,
             start_fit=start_fit,steps=steps,nr=nr,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:]))

