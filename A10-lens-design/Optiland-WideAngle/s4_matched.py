"""Paired topology study with exact (not wall-time) optical oracle caps.
One call returns a 35-column Jacobian, including three wavelengths and
the field-angle distortion profile. Every trial step, rejection, and
second-order correction is charged. Reuse best valid within the budget.
"""
from s4_rear import *
from model import physical
from s4_lagrange import SCALES,nnls,qp
from scipy.linalg import null_space

class Exhausted(Exception):pass

def runstage(job,y,second,n,m,disk,budget,spot=False,ridge=2.e-6):
    job.spot=spot
    fn=job.evaluate
    project=join2 if second else merge
    # Same physical representation of the original and new contact in this spot step.
    inactive=[6,21,31,job.zero]+([14,29] if second else [])
    free=np.setdiff1d(np.arange(33),inactive)
    trace=[];t0=time.monotonic();cpu=time.process_time()
    best=np.inf;cur=y.copy();rank0=None
    def evaluate(x,n,m):
        nonlocal cur,best,rank0
        if len(trace)>=budget:raise Exhausted
        try:
            r,g,a=fn(x,n,m)
        except (ValueError,ArithmeticError,AssertionError) as e:
            trace.append([None,None,None])
            raise ArithmeticError('rejected')
        if not (np.isfinite(r.j).all() and np.isfinite(g.j).all() and np.isfinite(g.v).all() and np.isfinite(r.v).all()):
            trace.append([None,None,None])
            raise ArithmeticError('nonfinite')
        f=val(r)
        z=np.minimum(g.v,0.)
        violation=max(-min(g.v),0.)
        merit=f+2.*max(0.,violation-1.e-7)+.01*np.linalg.norm(z)
        if rank0 is None:rank0=f
        trace.append([float(f),float(violation),float(merit)])
        if merit<best:
            cur=project(x);best=merit
        return r,g,a
    job.evaluate=evaluate
    restarts=0
    try:
        while len(trace)<budget:
            # Full steps, half steps and corrections count identically.
            anchor=cur.copy()
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    robust_solve(job,anchor,n,m,budget,disk,True,lm=ridge*10.**(restarts%3-1),limit=1.2)
                except np.linalg.LinAlgError:pass
            restarts+=1
    except Exhausted:pass
    finally:del job.evaluate
    assert len(trace)==budget
    meta=dict(n=n,m=m,disk=disk,budget=budget,spot=spot,calls=len(trace),failed=sum(x[0] is None for x in trace),
              restarts=restarts,initial=float(rank0),final=float(best),elapsed=time.monotonic()-t0,cpu=time.process_time()-cpu,trace=trace)
    return project(cur),meta


from types import FunctionType
def robust_qp(H,c,g,A):
    # Restore positive definiteness in the relative diagonal metric near
    # a critical angle. Add the same tiny relative floor in both arms.
    diagonal=np.maximum(np.diag(H),1.e-10)
    return qp(H+np.diag(diagonal*1.e-12),c,g,A)
robust_solve=FunctionType(solve.__code__,dict(solve.__globals__,qp=robust_qp),solve.__name__,solve.__defaults__)
def spotfun(a,slot,idx,absorb,pr,fields,n,m,energy_weights):
    X,Y=pr[:,:,5:,0],pr[:,:,5:,1]
    W=energy_weights/3.
    mean=(Y*W).sum(2).sum(1)
    return cat([X*np.sqrt(2.*W),(Y-mean[:,None,None])*np.sqrt(2.*W)]),mean

class Control(Contact):
    spot=False
    def evaluate(self,x,n,m):
        if not self.spot:return super().evaluate(x,n,m)
        f=Contact.evaluate
        return FunctionType(f.__code__,dict(f.__globals__,otf=spotfun),f.__name__,f.__defaults__)(self,x,n,m)

def study(src,tag,row='0',guard='.35',floor='.30',which='AB',power='1'):
    assert tag.startswith('s4')
    v=np.load('models/'+src+'.npz');name=str(v['src'])
    p,I=read(name)
    start=v['Y'][int(row)].copy()
    q0=physical(p[:33],I,13,*p[33:35]);q1=physical(start[:33],I,13,*start[33:35])
    diff=mat(q1,I)-mat(q0,I)
    assert np.max(abs(diff[:,0]))<1.e-9
    plan=[(4,5,0,208,True,1.e-5),(4,5,0,136,False,4.e-6),(5,6,0,85,False,3.e-6),
          (6,8,256,55,False,2.e-6),(8,10,256,40,False,1.e-6)]
    info=dict(source=name,seedbank=src,seed=int(row),matrix_diff=diff.tolist(),
        plan=plan,selection='Preselected fixed input for each arm. Geometry construction and independent checks are charged separately.',
        topology={})
    info['BFL']=float(-mat(q0,I)[0,0]/mat(q0,I)[1,0])
    for label in which:
        second=label=='B'
        Y=start.copy() if second else p.copy()
        dest=tag+label
        job,_=setup_rear(name,second,float(guard),float(floor))
        if not second:job.__class__=Control
        job.zero=int(np.argmax(abs(Y[:16])))
        stat=[]
        for n,m,disk,cnt,spot,ridge in plan:
            Y,result=runstage(job,Y,second,n,m,disk,int(cnt*float(power)),spot,ridge)
            stat.append(result)
            print(dest,n,len(stat),result['calls'],result['final'],result['cpu'],flush=True)

        job.spot=False
        r,g,A=state(job,Y,8,10,256)
        args=(physical2 if second else joint)(Y,I)
        test256=mtf(args,256);test512=mtf(args,512)
        z=dict(steps=stat,total=sum(t['calls']for t in stat),seconds=sum(t['cpu']for t in stat),at256=test256,at512=test512,
               slack=float(min(g.v)),T_min=float(min(job.T.v)),active=np.flatnonzero(g.v<2.e-5).tolist(),constraints=g.v.tolist())
        info['topology'][label]=z
        assert not Path('models/'+dest+'.json').exists()
        save(dest,Y[:33],I,13,*Y[33:35],joint=True,contact_after_element=3,contacts=[3,7] if second else [3],gap=job.gap,
             margin=z['slack'],predicted=val(r))
        np.savez('models/'+dest+'.npz',src=dest,Y=Y[None],I=I)
        Path('runs/'+tag+'_matched.json').write_text(json.dumps(info,indent=1)+'\n')
        print('tested',dest,z['total'],test256['score'],test512['score'],z['slack'],flush=True)
if __name__=='__main__':study(*sys.argv[1:])

