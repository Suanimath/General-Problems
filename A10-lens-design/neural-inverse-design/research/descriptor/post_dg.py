"""DG15. Instrument the official post-solver, retaining its original computations."""
import sys
import author
from base_dg import *
from lensgopt.optimization.ldg_ea import worker_main as worker

def starts():
    p=metadata()
    for i,(s,t) in enumerate([(1,-1),(-1,1),(1,1),(-1,-1)]):
        q=np.array(p['template_free'],float)
        q[[3,6]]=1.e3*np.array([s,t])
        yield f'public_{i}',theta(q,p['ids'])
    for exp,j in [('DG06',35),('DG14',0),('DG14',5),('DG14',34)]:
        x=read(DATA/exp/'candidates.json')[f'trial_{j}']
        yield f'{exp}_{j}',theta(x['q'],x['ids'])

def post(x,limit,guard,idx,total):
    counts=dict(F=0,J=0)
    names={'objective_theta':'F','objective_cont_int':'F','gradient_cont_int':'J'}
    def count(frame,event,arg):
        if event!='call':return
        name=frame.f_code.co_name
        if name in names and '/lensgopt/' in frame.f_code.co_filename:
            counts[names[name]]+=1
            guard.tick(idx,total)
    b=perf_counter();t=process_time()
    profile=sys.getprofile()
    try:
        sys.setprofile(count)
        v=worker._run_post_optimization_from_theta(topology='double-gauss',raw_theta=x,
               max_gradient_evals=limit,lbfgsb_ftol=1.e-7,lbfgsb_gtol=1.e-5)
    finally:
        sys.setprofile(profile)
    v.update(cpu=process_time()-t,wall=perf_counter()-b,calls=counts,initial=x)
    k=v['gradient_evaluations_used']
    require(counts['J']==k and counts['F'] in (2+2*k,3+2*k),f"calls {counts} gradient {k}")
    zx=np.asarray(v['raw_theta'])
    require(np.array_equal(zx[10:18],x[10:18]) and np.array_equal(zx[19:],x[19:]),'fixed part')
    for field in ('curvatures','distances','full_distances','lens_zmax_text'):
        v.pop(field,None)
    return v

def main(limit=50):
    author.validate()
    root=DATA/'DG15';guard=Guard(root)
    todo=list(starts())
    group={}
    for i,(label,x) in enumerate(todo):
        file=root/f'{label}.json'
        if not file.exists():
            v=post(x,limit,guard,i,len(todo))
            save(file,v)
        v=read(file)
        require(v['max_gradient_evals']==limit,'inconsistent budget')
        print(label,v['calls'],v['initial_objective_value']*1.e6,v['objective_value']*1.e6,round(v['cpu'],2),flush=True)
        group[label]=dict(q=v['raw_theta'][:19],ids=np.array(v['raw_theta'][19:],int),free=True,f=CODE_F,F=v['objective_value'])
        guard.tick(i+1,len(todo))
    save(root/'candidates.json',group)

if __name__=='__main__':main()
