"""Execute the published Optiland GlassExpert, including its SciPy local optimizer.

The algorithm and the SciPy wrapper imported from Optiland are unmodified.
This adapter supplies a problem interface for the contest geometry, optical
objective and soft feasibility costs. Neither scores nor geometries here are
official judge results. No partial trial replaces a completed GlassExpert run.
"""
import json, time, sys
from pathlib import Path
import numpy as np
from optiland.optimization.optimizer.scipy.glass_expert import GlassExpert
from optiland.optimization.optimizer.scipy.base import OptimizerGeneric
from d5gc_source import short, root, PIN_SHA, CODE, digest
import d5gc_meter as meter
from base import load, names, G, unique, ok
assert digest((root/CODE).read_bytes())==PIN_SHA

def simple(a):
    if isinstance(a,np.ndarray):return a.tolist()
    if isinstance(a,np.generic):return a.item()
    raise TypeError(type(a).__name__)
class Variable:
    def __init__(self,value,bounds=None,selection=None):
        self.value=value; self.bounds=bounds; self.glass_selection=selection
    def update(self,val):
        self.value=val if self.glass_selection is not None else float(val)
class Problem:
    def __init__(self,z,i,s,ids,eval_opts=(4,7,1.e-6,12.),hook=None,initial_value=0.):
        self.initial_value=initial_value
        self.by_name={short(j):int(j)for j in ids}
        assert len(self.by_name)==len(ids)
        self.z=z.copy();self.i=np.array(i,dtype=int);self.s=int(s)
        self.opts=eval_opts;self.hook=hook;self.history=[];self.nfev=0;self.nfail=0
        self.scale=np.array([1.,1.,1.,4.,1.,3.,1.,1.,.6])
        self.coords=np.array([0,1,2,3,4,5,8])
        limits=[(1.e-7 if s==10 else -15.,15.),(-22.,22.),(-22.,22.),(.200001,90.),(1.e-6,90.),(.200001,90.),(-.999999,.999999)]
        self.continuous=[Variable(float(z[j]/self.scale[j]),(a/self.scale[j],b/self.scale[j]))for j,(a,b)in zip(self.coords,limits)]
        self.glasses=[Variable(short(j),selection=list(self.by_name))for j in self.i]
        self.variables=self.continuous+self.glasses
        self.update_optics()
        assert np.array_equal(i,self.i)
    def update_optics(self):
        self.z[self.coords]=[v.value for v in self.continuous]
        self.z[self.coords]*=self.scale[self.coords]
        self.i[:]=[self.by_name[v.value]for v in self.glasses]
        # Observe OptimizeResult at the public sync point following a SciPy solve.
        # Neither the local solver nor its objective is patched or re-evaluated.
        caller=sys._getframe(1)
        if caller.f_code is OptimizerGeneric.optimize.__code__:
            result=caller.f_locals.get('result')
            if result is not None:
                self.history.append(dict(pair=self.i.tolist(),names=[names[j]for j in self.i],
                    z=self.z.tolist(),merit=float(result.fun),nfev=int(result.nfev),
                    njev=int(result.njev),nit=int(result.nit),success=bool(result.success),
                    status=int(result.status),detail=str(result.message),calls=self.nfev))
                if self.hook:self.hook('trial',self)
    def sum_squared(self):
        if self.hook:self.hook('check',self)
        self.nfev+=1
        ret,y=meter.call(self.z,self.i,self.s,*self.opts)
        if ret<0:self.nfail+=1
        return y[28]
def source_catalog():
    doc=json.loads(Path('runs/d5gc_source.json').read_bytes())
    ids=np.array(doc['catalog']['indices'],int)
    return ids,{k:tuple(v)for k,v in doc['catalog']['ndvd'].items()}
def small():
    tags=['BPH5','D-ZPK1A-25','N-KZFS11','FCD505','K-GFK68','N-BK7','N-F2','N-BAK1','N-FK5','N-SF11','N-LAK9','N-PK51']
    lut={short(i):int(i)for i in ok}
    return np.array([lut[k]for k in tags])
def assess(z,i,s):
    ok,b=meter.call(z,i,s,16,64,full=True)
    if ok!=1:return dict(status=ok,score=None,valid=False)
    d=z.copy();d[6]=10*b[21]
    return dict(status=ok,score=b[26],valid=bool(b[27]>=0.),slack=b[27],f=b[9],fc=b[10],
          z=d.tolist(),i=i.tolist(),ids=[names[j]for j in i],s=s)
def run(tag='d5gc_expert',key='r3fit90172',pool='small',nn='7',steps='1000',tol='0.001'):
    import challenge_evaluator
    from optiland.materials import downsample_glass_map, get_neighbour_glasses
    engine=challenge_evaluator.engine_provenance()
    assert not engine['mismatch'],engine
    # One-time compilation under guard, separate from per-arm runtime.
    meter.test()
    meter.read(True);nn=int(nn);steps=int(steps);tol=float(tol)
    order=names
    z,i,s=load(key)
    ids=small()if pool=='small' else source_catalog()[0]
    if pool=='small':assert len(ids)==12
    pre=assess(z,i,s)
    initial=meter.read(True)
    start=time.process_time();timer=time.monotonic()
    problem=Problem(z,i,s,ids)
    ge=GlassExpert(problem)
    result=ge.run(num_neighbours=nn,maxiter=steps,tol=tol,disp=False,verbose=False)
    elapsed=time.process_time()-start;wall=time.monotonic()-timer
    counts=meter.read(True)
    x=problem.z.copy();I=problem.i.copy()
    final=assess(x,I,s);accept=meter.read(True)
    ev=sum(x['nfev'] for x in problem.history)
    jac=sum(x['njev'] for x in problem.history)
    assert ev+5==counts['trace_calls']==problem.nfev and len(problem.history)==4*nn+1
    assert abs(result.fun-problem.history[-1]['merit'])<1.e-14
    # Replay the greedy state using only recorded trial costs, including
    # the original global pass and the two local neighbour rankings.
    cache=ge._get_nd_vd([short(a)for a in ids])
    comb=list(i)
    err=problem.initial_value
    stages=[]
    for q in range(4):
        j=q%2;trials=problem.history[q*nn:(q+1)*nn]
        if q<2:prop=list(downsample_glass_map(cache,nn))
        else:prop=get_neighbour_glasses(short(comb[j]),glass_dict=cache,num_neighbours=nn)
        assert [short(r['pair'][j])for r in trials]==prop
        assert all(r['pair'][1-j]==comb[1-j] for r in trials)
        prev=err;old=list(comb)
        for r in trials:
            if r['merit']<err:err=r['merit'];comb=r['pair']
        stages.append(dict(index=j,kind='global' if q<2 else 'local',initial=old,
                          before=prev,names=prop,selected=comb,after=err))
    assert np.array_equal(comb,I)
    out=dict(engine=engine,method='Optiland GlassExpert.run and OptimizerGeneric.optimize',
      key=key,source_sha256=PIN_SHA,pool=pool,glass_count=len(ids),neighbors=nn,
      maxiter=steps,tol=tol,wall_s=wall,cpu_s=elapsed,pre=pre,initial=initial,accept=accept,
      final=final,start_merit=problem.initial_value,merit=float(result.fun),counts=counts,
      scipy_gradient_calls=jac,scipy_function_calls=ev,failures=problem.nfail,
      stages=stages,history=problem.history)
    print('baseline',key,'before',pre.get('score'),'after',final['score'],'valid',final['valid'],
          'selected',comb,'cpu',elapsed,'evaluations',ev,'Jacobians',jac,'failed',problem.nfail)
    print('counters',counts,flush=True)
    dest=Path('runs/'+tag+'.json');assert not dest.exists()
    dest.write_text(json.dumps(out,default=simple,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
