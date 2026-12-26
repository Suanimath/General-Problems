"""Finite LDG continuation. All training optics go through these interfaces.

The value reserve covers the two calls made by author.score on every nomination.
Jacobian packets include the primal. To be conservative they are also counted
towards the value *call* ceiling. Full algebraic cross-products are charged
one call per pair even if their bound eliminates most of them without a trace.
"""
from base_dg import *
from image_dg import Image, Cap, run_local, samples, point, actual, parax
from mechanical import Mechanical, empty_charge
import nominal
from collections import Counter
import hashlib,json,sys,subprocess,time

NATIVE=6396
COLUMNS=('calls','rays','gradients','derivative_rays','algebraic')
class Exhausted(RuntimeError):
    """Not an arithmetic error. Never swallow this inside an optimizer."""

def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()

def inputs(directory,total=25000000):
    src=Path(directory)
    first=read(src/'first.json')
    caps=read(src/'limits.json')
    require(set(first)=={'scenario','upstream','seed','budget','first'},'unexpected input')
    require(set(caps)=={'first_sha256','calls','gradients','cpu_cap','wall_cap'},'unexpected caps')
    require(first['upstream']==UPSTREAM and first['scenario']=='DG99.5','specification')
    require(len(first['first'])==25 and [v['index']for v in first['first']]==list(range(1,26)),'prefix')
    require(all(set(v)=={'index','before','after','descriptor'}for v in first['first']),'prefix contents')
    require(first['budget']['calls']+caps['calls']==total and digest(first)==caps['first_sha256'],'input integrity')
    require(caps['gradients']>=0 and min(caps['cpu_cap'],caps['wall_cap'])>0,'caps')
    return first,caps

def under(count,caps):
    return (count['calls']+count['gradients']+count['algebraic']<=caps['calls']
        and count['rays']+count['derivative_rays']<=caps['calls']*NATIVE
        and count['gradients']<=caps['gradients']
        and count['derivative_rays']<=caps['gradients']*NATIVE)

def combined():
    u=os.times()
    return u.user+u.system+u.children_user+u.children_system

class Meter:
    def __init__(self,limits,guard=None):
        self.limits=limits
        self.guard=guard
        self.count=Counter(dict.fromkeys(COLUMNS,0))
        self.details={}
        self.events=[]
        self.stage='start'
        self.wall=perf_counter();self.cpu=process_time()
        self.soft=limits['gradients']
        self.until_wall=self.wall+.9*limits['wall_cap']
        self.until_cpu=self.cpu+.9*limits['cpu_cap']
        self.failures=Counter()
        self.lanes=1
    def available(self):
        a=self.count
        free=self.limits['calls']-(a['calls']+a['gradients']+a['algebraic'])
        return free,self.soft-a['gradients']
    def check(self,n=0,rays=0,j=0,drays=0,algebra=0):
        v,g=self.available()
        if n+j+algebra>v:raise Exhausted('ordinary calls')
        if j>g:raise Exhausted('derivative calls')
        overhead=self.lanes*(self.count['derivative_rays']+drays)
        if overhead>self.limits['gradients']*NATIVE:raise Exhausted('derivative lane reserve')
        if overhead+self.count['rays']+rays>self.limits['calls']*NATIVE:raise Exhausted('combined lane reserve')
        if rays>NATIVE*n or drays>NATIVE*j:raise ValueError('split oversized packet')
        if self.guard is not None:self.guard.tick(0,1)
        if perf_counter()>self.until_wall or process_time()>self.until_cpu:raise Exhausted('time reserve')
    def use(self,why,n=0,rays=0,j=0,drays=0,algebra=0,checked=False):
        if not checked:self.check(n,rays,j,drays,algebra)
        vals=(n,rays,j,drays,algebra)
        if min(vals)<0:raise ValueError('negative cost')
        label=self.stage+'/'+why
        if label not in self.details:self.details[label]=Counter()
        row=self.details[label]
        for k,v in zip(COLUMNS,vals):
            if v:self.count[k]+=int(v);row[k]+=int(v)
    def algebra(self,why,n):
        self.use(why,algebra=int(n))
    def snapshot(self):
        return dict(self.count,cpu=process_time()-self.cpu,wall=perf_counter()-self.wall)
    def mark(self,stage,**kwargs):
        self.stage=stage
        self.events.append(dict(stage=stage,spent=self.snapshot(),**kwargs))
    def export(self):
        h=Counter()
        for row in self.details.values():h.update(row)
        require(h==self.count and under(h,self.limits),'accounting')
        return dict(limits=self.limits,spent=self.snapshot(),events=self.events,by_stage=self.details,
                    failures=self.failures)

class Metered(Mechanical):
    """Preflight worst-case cost. Count any partial stop solve on exceptions."""
    def work(self,z,grad=False,pencil=False,probe=False):
        M=self.L.meter
        r=30 if probe else int(self.e.packet)
        stop=bool(self.L.real_stop)
        n,j=int(not grad),int(grad)
        M.check(n+(126+n)*stop,n*r+(126+n*15)*stop,j+j*stop,j*(r+15*stop))
        why='probe' if probe else 'optic'
        M.use(why,n,n*r,j,j*r,checked=True)
        if stop:old=self.L.stop_bill.copy()
        try:return super().work(z,grad,pencil,probe)
        except ArithmeticError:
            M.failures[M.stage+'/'+why]+=1
            raise
        finally:
            if stop:
                bill=self.L.stop_bill
                vals=[bill[k]-old[k]for k in ('value_calls','value_rays','jac_calls','jac_rays')]
                M.use('aim',*vals,checked=True)
                if vals[0]>126+n or vals[2]>j:raise RuntimeError('stop overrun')

class Search(Image):
    def __init__(self,meter,beta=.07,lat=.6,shop=(1.6,.65,.0178),margin=.32,buff=.009):
        # Old run_local uses a local log for diagnostics. All hard limits
        # are enforced in Metered *before* the corresponding optical call.
        super().__init__(Cap(10**15,10**15,10**8),None,f=CODE_F,free=True,beta=beta,
                    cylinder=True,margin=margin,buff=buff,shop=shop,lat=lat)
        self.meter=meter
        self.real_stop=False;self.engine=Metered
        self.stop_bill=empty_charge();self.rim_buffer=1.
        self.notes=[];self.proposals={};self.nomination=[]
    def packet(self,which='5c',rim=5,pivot=7,sign=-1.):
        return self.engine(self,samples(which,rim),pivot,sign)
    def status(self):
        return dict(beta=self.beta,lat=self.lat,shop=self.shop,real_stop=self.real_stop,
                    margin=self.margin,buff=self.buff)
    def nominal(self,z,grad=False):
        m=self.meter;n,j=int(not grad),int(grad)
        m.use('nominal',n,n*nominal.COST,j,j*nominal.COST)
        try:return nominal.model(z,grad)
        except ArithmeticError:
            m.failures[m.stage+'/nominal']+=1
            raise
    def local(self,z,steps,tag,which='5c',*,relax=False,unlock=(),pivot=7,rim=5,
              mu=.0015,limit=10**6,trust=.12,material_scale=.5,repair=True):
        slots=self.meter.available()[1]//(1+int(self.real_stop))
        if slots<=0 or limit<1:return None
        start=self.meter.snapshot()
        detail=dict(method=tag,rule=which,max_values=steps,relaxed=relax,pivot=pivot,**self.status())
        try:
            out=run_local(self,np.array(z,float),int(steps),which,rim,relax,unlock,mu,trust,repair,
                   material_scale=material_scale,tag=tag,nj=min(slots,int(limit)),pivot=pivot)
        except (ArithmeticError,ValueError,np.linalg.LinAlgError) as ex:
            out=dict(issue=str(ex))
        detail['cost']={k:v-start[k]for k,v in self.meter.snapshot().items()}
        if out:
            if 'cost' in out:detail['diagnostic']=out['cost']
            if 'issue' in out:detail['issue']=out['issue']
        self.notes.append(detail)
        if out and 'z' in out:
            detail['objective']=out['train']
            return out['z'],out['train']
    def nominate(self,z,g,tag,aim=True,slack=.01):
        # A search-stage feasibility check shared by all variants. Neither
        # the independent audit nor cross-seed scores are available here.
        z=np.asarray(z,float);g=np.asarray(g)
        if g.shape!=(6,) or g.dtype.kind not in 'iu' or min(g)<0 or max(g)>=120:
            raise ValueError('invalid catalogue IDs')
        actual(z,g);q=unpack(z,True)
        if not inside(q) or z[18]<3.:return
        prior=self.real_stop;self.real_stop=aim
        try:
            y,h,_,_=self.packet('7b',9,7,1. if z[7]>0 else -1.).work(z)
            if min(h)<-slack:return
            a=self.nominal(z)
            if abs(a['efl']-CODE_F)>1.e-7 or a['min_forward']<1.e-6:return
            if a['h'][:11,0].min()<-1.e-6:return
        except ArithmeticError:return
        finally:self.real_stop=prior
        if not np.isfinite(a['value']):raise RuntimeError('nonfinite optical merit')
        M=self.meter
        M.use('author_reserve',2,2*NATIVE)
        label='lens_%04d'%len(self.proposals)
        self.proposals[label]=dict(q=q,ids=g,f=CODE_F,free=True,F=a['value'])
        self.nomination.append(dict(name=label,tag=tag,estimate=a['value'],train=float(y[:,0]@y[:,0]),
                   stage=M.stage,slack=min(h),aim=aim,counters=M.snapshot()))
        return self.nomination[-1]
    def score(self,*args,**kwargs):
        raise RuntimeError('use metered nomination')
    def finish(self):
        raise RuntimeError('no implicit final evaluation')
    def store(self,where,**other):
        s=Path(where)
        save(s/'candidates.json',self.proposals)
        save(s/'search.json',dict(nominations=self.nomination,solver=self.notes,aim=self.stop_bill,
                   **self.meter.export(),**other))

def author_call(folder):
    """Fresh interpreter, cold JIT. Include startup in process accounting."""
    p=Path(folder).resolve()
    exe=os.environ['LDGPY']
    env=dict(os.environ,JAX_PLATFORMS='cpu',JAX_PLATFORM_NAME='cpu',JAX_ENABLE_X64='1',
             CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',
             JAX_ENABLE_COMPILATION_CACHE='false')
    t=perf_counter();u=combined()
    with (p/'replay.log').open('w')as stream:
        subprocess.run([exe,'-u',str(ROOT/'author.py'),'replay',str(p/'candidates.json')],
                        cwd=ROOT,stdout=stream,env=env,check=True)
    rows=read(p/'candidates.json')
    discrepancy=[]
    best=None
    for name,x in rows.items():
        y=read(p/'author'/(name+'.json'))
        require(all(y[k]==x[k]for k in ('q','ids','free','f')),'replay')
        discrepancy.append(abs(x['F']-y['F']))
        if best is None or best[0]>y['F']:best=(y['F'],name)
    return dict(count=len(rows),max_abs_difference=max(discrepancy,default=0.),best=best,
                cpu=combined()-u,wall=perf_counter()-t)

