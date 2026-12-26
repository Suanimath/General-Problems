"""A posteriori interval checks of continuous fields and two aperture models.

Submission files are read only. All ray recurrences, enclosure tests and
geometry checks are CUDA FP64. The host generates exact dyadic cell keys,
runs integer accounting and checks a set of device rounding results against
rational values. This is a separate validation, with no optical search.
"""
from fractions import Fraction as F
from collections import Counter
from pathlib import Path
from argparse import ArgumentParser
import hashlib,os,time
import numpy as np
import cupy as cp
from gpu_runtime import Receipt,digest
from gpu_score import Scalar
from gpu_verify import Verify,source_text,vectors
from base_dg import DATA,ROOT,EPD,catalog,save,read,require
import numpy_dg

RANGE=261440./2**20
OPTIONS=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true','--ftz=false')
LABELS=['gap_mm','min_discriminant','clearance_sq_mm2']
SIZES=60  # 11 + 11 + 3*11 + 5 pairs of doubles
CHUNK=1<<16

def differential_source():
    """Two independent Cartesian dual sweeps, xy then tan(field).

    Preserve the reference vector Snell law, propagate from the last
    intersection, and differentiate its own sphere root. Only the input
    differential and the determinant acceptance test change in the t pass.
    """
    src=source_text().split('extern "C" __global__ void reference')[0]
    for old,new in (
        ('bool stop_only=false','bool stop_only=false,bool field=false'),
        ('D phase=y*v;', '''if(field){
            // The axial cos is w=(1+t*t)^(-1/2), v=t*w.
            x.x=0.;y.x=-a[1];v.x=a[3]*a[3]*a[3];w.x=-a[2]*a[3]*a[3];
        }
        D phase=y*v;'''),
        ('out.det>1.e-9','field || out.det>1.e-9')):
        require(src.count(old)==1,'reference source changed')
        src=src.replace(old,new)
    return src+'''
extern "C" __global__ void differential(const double *bank,const double *xy,
                             int count,int pupil,double *data,int *status){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const double *a=bank+38*(i/pupil);
    double x=xy[2*(i%pupil)],y=xy[2*(i%pupil)+1];
    for(int sweep=0;sweep<2;++sweep){
        Ray r;
        int j=run(a,x,y,r,false,sweep!=0);
        if(j){status[i]=j;return;}
        D d[]={r.sx,r.sy,r.x,r.y,r.u,r.v};
        for(int k=0;k<6;++k){
            double *p=data+18*i+3*k;
            if(sweep)p[2]=d[k].x;
            else{p[0]=d[k].x;p[1]=d[k].y;}
        }
    }
}
'''

def above_tangent():
    # Machin identity, with alternating Taylor polynomials ending on
    # opposite sides for the two terms of pi.
    def partial(k,m):return sum(F((-1)**j,k**(2*j+1)*(2*j+1))for j in range(m))
    pi=16*partial(5,11)-4*partial(239,4)
    x=pi*14/180
    si=x-x**3/6+x**5/120
    co=1-x**2/2+x**4/24-x**6/720
    require(0<x<F(1,4) and co>0 and si/co<F(RANGE),'field envelope')
    return dict(maximum_tan=RANGE,upper_sin_over_lower_cos=float(si/co),upper_pi=float(pi))

def bank(v):
    require(len(v['q'])==(19 if v['free'] else 18),'prescription')
    q=v['q']
    # Keep the original radii. Take the reciprocal on device, outwards.
    p=np.r_[q[:5],0.,q[5:10],q[10:14],14.2530593,12.4281291,q[14:18],q[-1] if v['free']else 0.,
           numpy_dg.indices(v['ids'])[1:].T.ravel(),EPD/2,int(v['free'])]
    require(p.shape==(57,) and np.isfinite(p).all() and np.all(p[[0,1,2,3,4,6,7,8,9,10]]!=0.),'fixed inputs')
    return np.array(p,dtype=np.float64)

def sha_bytes(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()

def sentinel_inputs():
    rng=np.random.default_rng(20260415)
    x=np.ldexp(rng.uniform(-1.,1.,(256,2)),rng.integers(-36,36,(256,2)))
    return np.vstack([x,[[1.,2.**-53],[-1.,-2.**-53],[1.,3.],[-7.,-5.],[0.,.1],[1.e-152,-2.e-154]]])

class Encloser:
    def module(self,code,stem):
        # CuPy's generic code cache unconditionally adds -ftz=true. Direct
        # NVRTC keeps explicit directed rounding options exactly once.
        from cupy.cuda.compiler import compile_using_nvrtc
        obj,_=compile_using_nvrtc(code,options=OPTIONS,filename=stem+'.cu')
        target=Path(self.temp.name)/(stem+('.cubin' if obj.startswith(b'\x7fELF') else '.ptx'))
        target.write_bytes(obj)
        self.images[stem]=digest(target)
        return cp.RawModule(path=str(target))
    def __init__(self):
        from tempfile import TemporaryDirectory
        self.temp=TemporaryDirectory(prefix='dg_interval_')
        self.images={}
        src=ROOT/'gpu_enclose.cu'
        self.mod=self.module(src.read_text(),'interval')
        self.calls=Counter()
        self.events=Counter()
        self.devices=set()
        self.code=digest(src)
    def call(self,name,n,*args,module=None):
        kernel=(module if module is not None else self.mod).get_function(name)
        start=cp.cuda.Event();end=cp.cuda.Event()
        start.record()
        kernel(((n+63)//64,), (64,), tuple(np.int32(x)if isinstance(x,(int,np.integer))else x for x in args))
        end.record();end.synchronize()
        for x in args:
            if isinstance(x,cp.ndarray):
                require(x.device.id==0 and x.dtype in (cp.float64,cp.int32,cp.uint64),'kernel buffers')
                self.devices.add(x.device.id)
        self.calls[name]+=n
        self.events[name]+=float(cp.cuda.get_elapsed_time(start,end))
    def ledger(self):
        return dict(devices=sorted(self.devices),events_ms=self.events,threads=self.calls,
            precise_type='float64',source=self.code,options=OPTIONS,binaries=self.images)
    def sentinels(self):
        p=sentinel_inputs()
        n=len(p)
        y=cp.empty((n,5,2),dtype=cp.float64)
        self.call('sentinels',n,cp.asarray(p),n,y)
        r=y.get()
        require(np.isfinite(r).all() and np.all(r[...,0]<=r[...,1]),'interval order')
        mismatch=[]
        for i,(u,v)in enumerate(p):
            a=F(float(u));b=F(float(v))
            for k,x in enumerate((a+b,a-b,a*b,a/b,a*a+b*b)):
                l,h=map(F,r[i,k].tolist())
                if k==4:
                    require(l>=0,'sqrt positive')
                    l=l*l;h=h*h
                if not l<=x<=h:mismatch.append((i,k))
        require(not mismatch,'device outward rounding')
        return dict(pairs=n,checks=5*n,failures=len(mismatch),input=sha_bytes(p),output=sha_bytes(r),
                    nondegenerate=(r[...,0]<r[...,1]).sum(axis=0))
    def setup(self,v):
        self.p=bank(v)
        self.half=np.float64(self.p[55])
        model=self.model=cp.zeros((SIZES,2),dtype=cp.float64)
        status=cp.zeros(1,dtype=cp.int32)
        self.call('optics',1,cp.asarray(self.p),model,status)
        if int(status[0]):return dict(issue='paraxial setup')
        self.call('axial',1,model,self.half,status)
        if int(status[0]):return dict(issue='axial marginal '+str(int(status[0])))
        h=model.get()
        require(h.shape==(SIZES,2) and np.isfinite(h).all() and np.all(h[:,0]<=h[:,1]),'interval model')
        return dict(input=self.p,input_sha=sha_bytes(self.p),entrance=h[55],paraxial_back=h[56],efl=h[57],
                   stop_sq=h[58],magnification_mm=h[59])
    def geometry(self,limits):
        self.limits=cp.asarray(limits,dtype=cp.float64)
        require(self.limits.shape==(11,) and min(limits)>0. and np.isfinite(limits).all(),'radial bounds')
        gaps=cp.zeros((10,2),dtype=cp.float64)
        rc=cp.zeros(1,dtype=cp.int32)
        self.call('mechanics',1,self.model,self.limits,gaps,rc)
        k=int(rc[0])
        return dict(status=k,envelope_mm=limits,minimum_gap_lower_mm=float(gaps[:,0].min())if k!=1 else None,
                    gap_ranges=gaps.get() if k!=1 else None)
    def points(self,v,verifier):
        angles=np.array([0.,2.7,7.,9.8,14.])
        u=np.arange(20)*np.pi/10.
        p=np.vstack([[0.,0.],[0.,1.],[0.,-1.],np.c_[np.sin(u),np.cos(u)],
               np.random.default_rng(20260415).uniform(-.6,.6,(51,2))])
        z=np.asarray([[x,y,t,k]for t in np.tan(np.deg2rad(angles)) for k in range(3) for x,y in p])
        n=len(z)
        status=cp.zeros(n,dtype=cp.int32)
        data=cp.empty((n,37,2),dtype=cp.float64)
        a,h,_,_,_=verifier.trace(v,angles,p,'enclosure_fixture')
        base=cp.concatenate([h*h,a[...,[22,23,17,0,1,2,3,12]]],axis=-1).reshape(n,19)
        derivatives=cp.empty((n,18),dtype=cp.float64)
        code=differential_source()
        self.call('differential',n,cp.asarray(vectors(v,angles)[0]),cp.asarray(p),n,len(p),derivatives,status,
                  module=self.module(code,'differential'))
        require(int(cp.max(cp.abs(status)))==0,'Cartesian derivatives')
        ref=cp.concatenate((base,derivatives),axis=1)
        require(bool(cp.isfinite(ref).all()),'Cartesian values')
        def trial(half):
            center=z.copy()
            requested=half*np.array([1.,1.,.25])
            if half:
                center[:,:3]+=np.random.default_rng(38142).uniform(-.95,.95,(n,3))*requested
                require(np.all(np.abs(center[:,:3]-z[:,:3])<requested),'point in test box')
            self.call('points',n,self.model,cp.asarray(center),n,self.half,np.float64(half),status,data)
            require(int(cp.max(cp.abs(status)))==0,'point or box ray')
            d=cp.maximum(0.,cp.maximum(data[...,0]-ref,ref-data[...,1]))
            gap=float(cp.max(d))
            width=cp.max(data[...,1]-data[...,0],axis=0).get()
            require(bool(cp.isfinite(data).all()) and bool((data[...,0]<=data[...,1]).all()) and
                    gap<1.e-7 and (half>0 or max(width)<1.e-5),'independent point calibration')
            return dict(n=n,maximum_width=width,maximum_outside_mm_or_derived_units=gap,max_by_column=d.max(axis=0).get(),
                      inside_counts=cp.sum(d==0.,axis=0).get(),half_widths=requested,center=sha_bytes(center),
                      gradient_count=n*18,max_derivative_gap=float(cp.max(d[:,19:])))
        return dict(**trial(0.),box=trial(2.**-16),receipt=verifier.stats[-1],
                    reference_source=hashlib.sha256(code.encode()).hexdigest(),sweeps=2*n)
    def level(self,keys,depth,actual,R):
        require(0<=depth<=18 and R in (1.,1.0625,1.125,1.1875,1.25,1.375,1.5),'dyadic representation')
        codes=Counter();parts=[];margins=np.full(3,np.inf)
        trace=hashlib.sha256()
        for lo in range(0,len(keys),CHUNK):
            batch=keys[lo:lo+CHUNK];n=len(batch)
            values=cp.full((n,3),cp.inf,dtype=cp.float64)
            code=cp.zeros(n,dtype=cp.int32)
            self.call('octants',n,self.model,cp.asarray(batch,dtype=cp.uint64),n,depth,int(actual),np.float64(R),
                      np.float64(RANGE),self.half,self.limits,code,values)
            s=code.get()
            trace.update(s.tobytes())
            require(s.shape==(n,) and s.min()>=-2,'unexpected return')
            if (s>0).any():parts.append(batch[s>0])
            k,f=np.unique(s,return_counts=True)
            codes.update({int(i):int(v) for i,v in zip(k,f)})
            if (s==0).any():
                mins=cp.min(values,axis=0).get()
                require(min(mins)>0. and np.isfinite(mins).all(),'finite positive bound')
                margins=np.minimum(margins,mins)
        failed=np.concatenate(parts) if parts else np.empty(0,dtype=np.uint64)
        passed=codes[0];outside=codes[-1];blocked=codes[-2]
        require(len(failed)+passed+outside+blocked==len(keys),'cell accounting')
        return failed,dict(depth=depth,total=len(keys),passed=passed,outside=outside,blocked=blocked,
                  unresolved=len(failed),margins=margins if passed else None,codes=dict(sorted(codes.items())),
                  input=sha_bytes(keys),classification=trace.hexdigest(),pending=sha_bytes(failed))


    def tree(self,actual,R,budget,depth,path):
        stamp=time.perf_counter()
        levels=[]
        count=0
        keys=np.arange(6,dtype=np.uint64)
        volume=F(0)
        for d in range(depth+1):
            pending,stats=self.level(keys,d,actual,R)
            count+=len(keys)
            levels.append(stats)
            volume+=F(len(keys)-len(pending),8**d)
            require(volume+F(len(pending),8**d)==6,'partition')
            stats.update(wall=time.perf_counter()-stamp)
            print(path.name,d,len(keys),len(pending),stats['codes'],round(stats['wall'],2),flush=True)
            save(path.with_suffix('.live.json'),dict(actual=actual,R=R,levels=levels))
            if not len(pending) or count+8*len(pending)>budget or d==depth:break
            keys=((pending[:,None]<<np.uint64(3))+np.arange(8,dtype=np.uint64)).ravel()
            require(int(keys.max())<6*8**(d+1),'Morton key')
        bounds=[v['margins'] for v in levels if v['margins']is not None]
        closed=(volume==6 and not len(pending) and len(bounds)>0)
        margins=dict(zip(LABELS,np.min(bounds,axis=0))) if bounds else None
        return dict(actual=actual,R=R,levels=levels,cells=count,unresolved=len(pending),
             unresolved_fraction=float(1-volume/6),depth=d,closed=closed,
             passed_cell_minima=margins,first_pending=pending[:32],wall=time.perf_counter()-stamp)
    def one(self,src,name,v,refs,args,verify):
        root=args.root/name
        rc=self.setup(v)
        result=dict(model=rc,file=digest(src),name=name,F=v['F'],audit=digest(refs),certified_both=False)
        if 'issue'in rc:return result
        if args.fixture:result['checks']=self.points(v,verify)
        info=read(refs)
        require(info['F']==read(refs.with_name('author.json'))['F'],'independent score')
        nominal=info['grid81'].get('h_max')
        actual=info['real21'].get('h_max')
        measured={'nominal':nominal,'actual':actual}
        if not nominal:return result
        # Observations supply a *proposal* for clear apertures only.
        # Outward calculations must then prove both the mechanical separation
        # and the inclusion of all footprints in this proposed geometry.
        if actual is not None:
            both=np.maximum(nominal,actual)
            acceptable=self.choose(both)
            if acceptable['status']==0:measured=dict(nominal=both,actual=both)
        for label,sample in measured.items():
            if sample is None:continue
            geom=self.choose(sample)
            record=result[label]=dict(geometry=geom,certified=False)
            if geom['status']:
                record['issue']='no positive common-cylinder clearance at proposed radii'
                continue
            R=args.radius if label=='actual' else 1.
            trial=self.tree(label=='actual',R,args.max_cells,args.max_depth,root/label)
            record.update(tree=trial,certified=trial['closed'])
        result['certified_both']=all(result.get(k,{}).get('certified') for k in measured)
        result['same_apertures']=bool(result['certified_both'] and
          np.array_equal(result['nominal']['geometry']['envelope_mm'],result['actual']['geometry']['envelope_mm']))
        return result
    def choose(self,sample):
        # Extra width keeps strict inequalities away from the boundary.
        for factor in (1.013,1.010,1.008,1.007,1.00625,1.006):
            geo=self.geometry(factor*np.asarray(sample))
            geo['factor']=factor
            if geo['status']==0:break
        return geo

def main():
    ap=ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('input',type=Path,nargs='+')
    ap.add_argument('--fixture',action='store_true')
    ap.add_argument('--max-cells',type=int,default=12000000)
    ap.add_argument('--max-depth',type=int,default=14)
    ap.add_argument('--radius',type=float,default=1.125)
    args=ap.parse_args()
    require(os.environ.get('DG_GUARDED')=='1','use gpu_guard')
    require(0<=args.max_depth<=18 and 6<=args.max_cells<=40000000,'budget')
    rc=Receipt(args.root);score=Scalar(rc);e=Encloser()
    verify=Verify(rc) if args.fixture else None
    notes=dict(script=digest(__file__),source=e.code,options=OPTIONS,field=above_tangent(),device=rc.meta,
            sentinels=e.sentinels(),max_depth=args.max_depth,max_cells=args.max_cells,R=args.radius,fixture=args.fixture)
    save(args.root/'specification.json',notes)
    seen=set()
    for src in args.input:
        for name,v in read(src).items():
            require(name not in seen and name.isidentifier(),'unambiguous labels')
            seen.add(name)
            d=src.parent/'gpu_audit'/name
            formula=read(d/'author.json')
            y=score(v)
            require(all(np.array_equal(formula[k],y[k])for k in ['q','ids','free','F','f','epd','iors']),'frozen submission')
            require(np.array_equal(formula['iors'],numpy_dg.indices(v['ids'])),'catalogue')
            report=e.one(src,name,v,d/'verification.json',args,verify)
            save(args.root/name/'enclosures.json',report)
            save(args.root/'cost.json',e.ledger());rc.sync()
            print(name,report['certified_both'],report.get('same_apertures'),flush=True)
    if args.fixture:
        require(seen=={'DG06_35','DG31_38'},'calibration only')
        k=read(args.root/'DG31_38/enclosures.json')
        require(k['actual']['geometry']['status']!=0,'negative clearance stress test')

if __name__=='__main__':main()

