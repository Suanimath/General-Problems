"""CUDA version of the DG spherical training packet and its implicit mechanical rim.

The host only launches kernels, selects rules and checks finite outputs. All
primal/tangent rays, aperture tests, field residuals and slacks are on device.
"""
from base_dg import *
from fast_dg import Bundle
from gpu_runtime import digest,processes,nvinit
from collections import Counter
import time
import cupy as cp

class Accelerator:
    def __init__(self,receipt,graph=False):
        self.rc=receipt
        require(receipt.meta['backend']=='gpu' and cp.cuda.runtime.getDeviceCount()==1,'one CUDA device')
        self.file=ROOT/'gpu_rays.cu'
        self.device=cp.cuda.Device()
        self.sha=digest(self.file)
        self.kernels=cp.RawModule(code=self.file.read_text(),options=('--std=c++17','--prec-div=true','--prec-sqrt=true'))
        self.cache={}
        self.graph=graph
        self.graphs={}
        self.launched=Counter()
        self.records={}
        self.gpu_events=[]
        self.reports=[]
        self.calls=0
        self.rays=0
        self.jrays=0
        self.failed=0

    def run(self,name,n,*args):
        if name not in self.cache:self.cache[name]=self.kernels.get_function(name)
        B=128 if n>=128 else 64 if n>=64 else 32
        self.cache[name](((n+B-1)//B,), (B,), tuple(np.int32(x) if isinstance(x,(int,np.integer)) else x for x in args))
        self.launched[name]+=1

    def mark(self,label,n):
        self.calls+=n
        t=cp.cuda.Event()
        t.record()
        return (label,n,t,time.perf_counter())

    def end(self,mark,checks):
        tag,n,start,t0=mark
        stop=cp.cuda.Event()
        stop.record()
        for x in checks:
            require(x.dtype==np.float64 and x.device.id==self.device.id,tag+' dtype/device')
        stop.synchronize()
        t=cp.cuda.get_elapsed_time(start,stop)
        row=self.records.setdefault(tag,dict(cuda_id=int(self.device.id),dtype='float64',batches=0,designs=0,
                          event_ms=0.,host_seconds=0.,first_shapes=[list(x.shape) for x in checks]))
        row['batches']+=1;row['designs']+=n
        row['event_ms']+=t;row['host_seconds']+=time.perf_counter()-t0
        if row['batches']==1:
            require(os.getpid() in processes(nvinit()),'missing CUDA PID')
            row['first_ms']=t

    def export(self):
        return dict(graphs=dict(enabled=self.graph,executions=sum(g.count for g in self.graphs.values()),
                     captures=len(self.graphs),bytes=sum(g.bytes for g in self.graphs.values())),kernels=self.launched,counts=self.records,sha256=self.sha,pid=os.getpid(),device=self.rc.meta['uuid'],
                    cupy=cp.__version__,compute_capability=self.device.compute_capability,
                    cuda_runtime=cp.cuda.runtime.runtimeGetVersion(),pool_total=cp.get_default_memory_pool().total_bytes(),
                    designs=self.calls,rays=self.rays,derivative_rays=self.jrays,invalid=self.failed)

    def trace(self,z,rays,K,diameter=EPD):
        B=len(z);N=len(rays)
        require(z.shape==(B,37) and rays.shape==(N,5) and K in (1,38),'shape')
        err=cp.zeros(B,dtype=cp.int32)
        y=cp.empty((B,3,N,2,K),dtype=cp.float64)
        r=cp.empty((B,3,N,11,K),dtype=cp.float64)
        par=cp.empty((B,4,K),dtype=cp.float64)
        q=cp.empty((B,3,N,5),dtype=cp.float64)
        cover=cp.empty((B,11,K),dtype=cp.float64)
        self.run('paraxial',B*K,z,B,K,par,err)
        self.run('propagate',B*3*N*K,z,par,rays,B,K,N,np.float64(diameter),y,r,q,err)
        self.run('footprint',B*11,r,B,K,N,cover)
        if K>1:self.jrays+=B*3*N
        else:self.rays+=B*3*N
        return y,par,cover,q,err

    def mechanical(self,z,K,err,buffer=1.):
        B=len(z)
        a=cp.zeros((B,11,K),dtype=cp.float64)
        cover=cp.empty_like(a)
        counts=cp.zeros(B,dtype=cp.int32)
        launch=cp.zeros((B,14),dtype=cp.float64)
        y=cp.empty((B,14,11,K+int(K>1)),dtype=cp.float64)
        self.run('ref_axis',B*K,z,B,K,a,err)
        self.run('aim',B*14,z,a,B,K,launch,counts,err)
        self.run('aim_real',B*14*(K+(K>1)),z,a,launch,B,K,y,err)
        self.run('envelope',B*11*K,a,y,B,K,np.float64(buffer),cover)
        if K>1:self.jrays+=B*15
        else:self.rays+=B*15
        return cover,counts

    def get_rule(self,e):
        if e not in self.cache:
            self.cache[e]=(cp.asarray(e.bun,dtype=cp.float64,order='C'),cp.asarray(e.weights,dtype=cp.float64),
                cp.asarray(e.sq.ravel(),dtype=cp.float64),cp.asarray(e.idx,dtype=cp.int32),
                cp.asarray(e.small,dtype=cp.int32),cp.asarray(e.bun[e.small],dtype=cp.float64,order='C'),
                cp.arange(10,dtype=cp.int32))
        return self.cache[e]

    def packet(self,holder,z,grad=False,pencil=False,probe=False):
        if self.graph and len(z)==1:
            from gpu_graph import Graph,signature
            key=signature(holder,grad,pencil,probe)
            if key not in self.graphs:self.graphs[key]=Graph(self,key)
            return self.graphs[key].run(holder,z)
        L=holder.L
        K=38 if grad else 1
        B=len(z)
        mark=self.mark(('probe' if probe else 'rule')+('_jac' if grad else '_value')+('_aim' if L.real_stop else ''),B)
        source,w,sq,idx,pick,test,ten=self.get_rule(holder.e)
        points=cp.asarray(z,dtype=cp.float64,order='C')
        p=cp.asarray(holder.p,dtype=cp.float64)
        rays=test if probe else source
        N=len(rays)
        main=0 if probe else holder.e.main
        nr=0 if probe else holder.nr
        ns=holder.ns
        nc=holder.nc
        want_sm=int(probe or pencil)
        y,par,cover,q,err=self.trace(points,rays,K)
        if L.real_stop:
            rim,counts=self.mechanical(points,K,err,L.rim_buffer)
        else:
            rim=cover;counts=None
        # Contiguous output makes one device-to-host copy sufficient for the numerical arrays.
        out=cp.empty((B,nc+nr+ns*want_sm,K),dtype=cp.float64)
        H=cp.empty((B,nc,K),dtype=cp.float64)
        R=cp.empty((B,max(1,nr),K),dtype=cp.float64)
        sm=cp.empty((B,ns,K),dtype=cp.float64)
        self.run('slacks',B*K,points,p,cover,rim,y,B,K,N,nc,int(L.real_stop),H,err)
        self.run('residual',B*K,p,y,w,sq,idx,ten if probe else pick,B,K,N,main,nr,ns,want_sm,R,sm,err)
        out[:,:nc]=H
        if nr:out[:,nc:nc+nr]=R
        if want_sm:out[:,nc+nr:]=sm
        self.end(mark,[y,par,cover,out])
        values=out.get();bad=err.get()
        self.failed+=np.count_nonzero(bad)
        if L.real_stop:
            aux=int(counts.get().sum())
            require(aux<=B*126,'stop solve budget')
            self.rays+=aux
            bill=L.stop_bill
            bill['attempts']+=B
            bill['value_calls']+=aux+B*(not grad)
            bill['jac_calls']+=B*grad
            bill['value_rays']+=aux+B*15*(not grad)
            bill['jac_rays']+=B*15*grad
        valid=(bad==0)
        require(np.isfinite(values[valid]).all(),'non-finite optical output')
        return bad,values[:,nc:nc+nr],values[:,:nc,0],values[:,:nc,1:],values[:,nc+nr:] if want_sm else None

    def nominal(self,z,e,grad=False,profile=False):
        """Symmetry-reduced native grid + six auxiliary edges, only for feasible rays."""
        K=38 if grad else 1
        mark=self.mark('nominal_jac' if grad else 'nominal',1)
        points=cp.asarray(z[None,:],dtype=cp.float64,order='C')
        rays=cp.asarray(e.bun,dtype=cp.float64,order='C')
        y,par,cover,q,err=self.trace(points,rays,K)
        E=cp.empty((6,11,K),dtype=cp.float64)
        self.run('edge_aux',6*K,points,par,1,K,E,err)
        if grad:self.jrays+=6
        else:self.rays+=6
        a=cp.asarray(e.idx,dtype=cp.int32)
        u=((y[0,:,3:]-y[0][:,a])*cp.asarray(e.sq)).reshape((-1,K))
        h=E[cp.argmin(E[:,:,0],axis=0),cp.arange(11)].copy()
        h[:,0]-=.25
        c=cp.zeros((10,K),dtype=cp.float64)
        c[0,0]=points[0,18]-3.
        c[1:,0]=points[0,10:19]-.1
        if grad:
            c[0,19]=1.
            c[1:,1:]=cp.eye(37,dtype=cp.float64)[10:19]
        h=cp.concatenate([h,c])
        f=par[0,0].copy()
        f[0]-=CODE_F
        cost=cp.sum(u[:,0]**2)+f[0]**2+cp.sum(cp.minimum(h[:,0],0.)**2)
        step=cp.min(q[0,:,:,0])
        audit={}
        if profile:
            require(not e.full and len(z)==37 and e.main==len(e.bun),'native mirror rule')
            coef=cp.zeros((4,3),dtype=cp.float64)
            self.run('focus_quadratics',3,y,q,a,cp.asarray(e.weights),len(e.bun),K,coef,err)
            plane=cp.concatenate([coef.ravel(),y[0,0,1:3,1,0],q[0,0,1:3,3],
                                 cp.min(q[0,:,:,4]).reshape(1)])
        self.end(mark,[y,par,cover,h,cost,u])
        if int(err.get()[0]):
            self.failed+=1
            raise ArithmeticError('native bundle invalid')
        if profile:
            flat=plane.get()
            require(flat.shape==(17,) and np.isfinite(flat).all(),'projection shape')
            audit=dict(quadratics=flat[:12].reshape(4,3),chief=flat[12:14],slopes=flat[14:16],
                       last_forward=flat[16])
        a=par.get()[0]
        return dict(**audit,u=u.get(),h=h.get(),f=f.get(),value=float(cost),efl=a[0,0],bfl=a[2,0],
                    dB=a[2,1:26],clearance=cover.get()[0],min_forward=float(step))


class DevicePacket(Bundle):
    """Apply conservative budget accounting before CUDA dispatch, including failures."""
    def __init__(self,L,*args,**kw):
        super().__init__(L,*args,**kw)
        self.L=L
    def work_many(self,z,grad=False,pencil=False,probe=False):
        z=np.asarray(z,dtype=np.float64,order='C')
        L=self.L
        M=L.meter
        r=30 if probe else int(self.e.packet)
        B=len(z)
        aim=L.real_stop
        n,j=int(not grad),int(grad)
        M.check(B*(n+(126+n)*aim),B*(n*r+(126+n*15)*aim),B*(j+j*aim),B*j*(r+15*aim))
        why='probe' if probe else 'optic'
        M.use(why,n*B,n*B*r,j*B,j*B*r,checked=True)
        old=L.stop_bill.copy()
        bad,h0,h,g,sm=L.accel.packet(self,z,grad,pencil,probe)
        if aim:
            vals=[L.stop_bill[k]-old[k]for k in ('value_calls','value_rays','jac_calls','jac_rays')]
            M.use('aim',*vals,checked=True)
        if np.any(bad):M.failures[M.stage+'/'+why]+=int(np.count_nonzero(bad))
        return bad,h0,h,g,sm
    def work(self,z,grad=False,pencil=False,probe=False):
        bad,y,h,g,v=self.work_many(z[None,:],grad,pencil,probe)
        if bad[0]:raise ArithmeticError('device ray '+str(bad[0]))
        return y[0],h[0],g[0],v[0] if v is not None else None

from search_cost import Search,nominal
class DeviceSearch(Search):
    def __init__(self,accel,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.engine=DevicePacket
        self.accel=accel

    def nominal(self,z,grad=False,profile=False):
        m=self.meter;n,j=int(not grad),int(grad)
        m.use('nominal',n,n*nominal.COST,j,j*nominal.COST)
        try:return self.accel.nominal(z,nominal.RULE,grad,profile)
        except ArithmeticError:
            m.failures[m.stage+'/nominal']+=1
            raise


    def nearest(self,A,B,k,pa,pb):
        m,n=len(A),len(B)
        require(A.shape[1]==B.shape[1] and min(m,n,k)>0,'pair shape')
        a=self.accel
        mark=a.mark('glass_pairs',m*n)
        args=[cp.asarray(t,dtype=cp.float64,order='C') for t in (A,B,pa,pb)]
        cost=cp.empty(m*n,dtype=cp.float64)
        a.run('pair_metric',m*n*32,*args,m,n,A.shape[1],cost)
        a.end(mark,[cost])
        values=cost.get()
        require(np.isfinite(values).all(),'nonfinite material metric')
        # Stable ID tie-breaking on host. All m*n combinations have been charged.
        pairs=np.argsort(values,kind='stable')[:k]
        return values[pairs],pairs//n,pairs%n,dict(full=m*n,rechecked=m*n,original_dim=A.shape[1],
                                                    rank=None,device='cuda',formula='direct squared sum')

