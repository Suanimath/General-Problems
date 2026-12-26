"""Stream-capture path for the B=1 residual and tangent evaluation.

This is a launch-only optimization. We capture the unmodified CUDA kernels
once per shape with no evaluation during capture. Inputs and outputs use
pinned host staging buffers which never escape. Only one launch is in flight.
"""
from collections import Counter
import cupy as cp
import numpy as np
from base_dg import EPD,require
runtime=cp.cuda.runtime

def signature(holder,grad,pencil,probe):
    L=holder.L
    return (holder.e,holder.nc,holder.nr,holder.ns,bool(grad),bool(pencil or probe),
            bool(probe),bool(L.real_stop),float(L.rim_buffer))

def pinned(d):
    m=cp.cuda.alloc_pinned_memory(d.nbytes)
    return np.frombuffer(m,dtype=d.dtype,count=d.size).reshape(d.shape)

def to_device(h,d,s):
    require(h.nbytes==d.nbytes and h.flags.c_contiguous,'host input')
    runtime.memcpyAsync(d.data.ptr,h.ctypes.data,h.nbytes,runtime.memcpyHostToDevice,s.ptr)

def to_host(d,h,s):
    require(h.nbytes==d.nbytes and h.flags.c_contiguous,'host output')
    runtime.memcpyAsync(h.ctypes.data,d.data.ptr,h.nbytes,runtime.memcpyDeviceToHost,s.ptr)

class Graph:
    def __init__(self,acc,key):
        e,nc,nr,ns,grad,small,probe,aim,buffer=key
        self.acc=acc
        self.grad=grad
        self.aim=aim
        self.names=Counter()
        self.count=0
        self.stream=s=cp.cuda.Stream(non_blocking=True)
        self.storage=[]
        self.nodes=[]
        def allocate(*shape,kind=cp.float64):
            x=cp.empty(shape,dtype=kind,order='C')
            require(x.device.id==acc.device.id and x.dtype==kind,'device mismatch')
            self.storage.append(x)
            return x
        def add(name,n,*args):
            if name not in acc.cache:acc.cache[name]=acc.kernels.get_function(name)
            block=128 if n>=128 else 64 if n>=64 else 32
            self.names[name]+=1
            self.nodes.append((acc.cache[name],((n+block-1)//block,),(block,),
              tuple(np.int32(x) if isinstance(x,(int,np.integer)) else x for x in args)))
        source,w,sq,idx,pick,test,ten=acc.get_rule(e)
        rays=test if probe else source
        K=38 if grad else 1
        N=len(rays)
        main=e.main if not probe else 0
        self.nr=nr=nr if not probe else 0
        self.rays=N*3
        points=allocate(1,37)
        p=allocate(13)
        err=allocate(1,kind=cp.int32)
        self.inputs=[(pinned(d),d)for d in (points,p)]
        resets=[err]
        par=allocate(1,4,K)
        y=allocate(1,3,N,2,K)
        depth=allocate(1,3,N,11,K)
        q=allocate(1,3,N,5)
        cover=allocate(1,11,K)
        add('paraxial',K,points,1,K,par,err)
        add('propagate',3*N*K,points,par,rays,1,K,N,np.float64(EPD),y,depth,q,err)
        add('footprint',11,depth,1,K,N,cover)
        rim=cover
        if aim:
            a=allocate(1,11,K);rim=allocate(1,11,K)
            calls=allocate(1,kind=cp.int32)
            height=allocate(1,14)
            ring=allocate(1,14,11,K+int(grad))
            resets.extend([a,calls,height])
            add('ref_axis',K,points,1,K,a,err)
            add('aim',14,points,a,1,K,height,calls,err)
            add('aim_real',14*(K+grad),points,a,height,1,K,ring,err)
            add('envelope',11*K,a,ring,1,K,np.float64(buffer),rim)
        H=allocate(1,nc,K);R=allocate(1,max(nr,1),K);sm=allocate(1,ns,K)
        add('slacks',K,points,p,cover,rim,y,1,K,N,nc,int(aim),H,err)
        add('residual',K,p,y,w,sq,idx,ten if probe else pick,1,K,N,main,nr,ns,int(small),R,sm,err)
        self.small=small
        self.out=[(d,pinned(d)) for d in [err,H]+([R] if nr else [])+([sm]if small else [])+([calls]if aim else [])]
        cp.cuda.get_current_stream().synchronize()
        with s:
            s.begin_capture()
            for h,d in self.inputs:to_device(h,d,s)
            for d in resets:runtime.memsetAsync(d.data.ptr,0,d.nbytes,s.ptr)
            for f,grid,block,args in self.nodes:f(grid,block,args)
            for d,h in self.out:to_host(d,h,s)
            self.graph=s.end_capture()
        self.checks=[y,par,cover,H,R,sm]
        self.bytes=sum(x.nbytes for x in self.storage)

    def run(self,holder,z):
        s=self.stream;a=self.acc
        require(z.shape==(1,37) and holder.p.shape==(13,),'single only')
        self.inputs[0][0][...]=z
        self.inputs[1][0][...]=holder.p
        with s:
            token=a.mark('graph_'+('jac' if self.grad else 'value')+('_aim' if self.aim else ''),1)
            self.graph.launch(s)
            self.count+=1
            a.launched.update(self.names)
            a.end(token,self.checks)
        # Must not return views into pinned memory. Iterates can survive many calls.
        out=iter(h for d,h in self.out)
        bad=next(out).copy()
        H=next(out).copy()
        R=next(out).copy() if self.nr else H[:,:0,:]
        sm=next(out).copy() if self.small else None
        if self.grad:a.jrays+=self.rays+15*int(self.aim)
        else:a.rays+=self.rays+15*int(self.aim)
        if self.aim:
            aux=int(next(out)[0])
            require(0<=aux<=126,'aim cost')
            a.rays+=aux
            bill=holder.L.stop_bill
            bill['attempts']+=1
            bill['value_calls']+=aux+int(not self.grad)
            bill['jac_calls']+=int(self.grad)
            bill['value_rays']+=aux+15*int(not self.grad)
            bill['jac_rays']+=15*int(self.grad)
        if bad[0]:a.failed+=1
        else:
            require(np.isfinite(H).all() and np.isfinite(R).all() and
                    (sm is None or np.isfinite(sm).all()),'non-finite CUDA graph output')
        return bad,R,H[:,:,0],H[:,:,1:],sm

