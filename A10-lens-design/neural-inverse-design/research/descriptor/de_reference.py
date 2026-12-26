"""LD01: call the unmodified example objective with the notebook cell 9 parameters.
Deterministic value tape supports resuming at a whole population boundary.
"""
from base_dg import *
import hashlib,sys,json,subprocess
import scipy
from scipy.optimize import differential_evolution
import jax
jax.config.update('jax_enable_x64',True)
GPU_RUN='DG_DE_GPU' in os.environ
if not GPU_RUN:require(os.environ.get('JAX_PLATFORMS')=='cpu' and os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU only')
example=Path(os.environ['LDG'])/'examples'
sys.path.insert(0,str(example))
import double_gauss_objective as de

def run():
    if GPU_RUN:
        from gpu_runtime import Receipt, fingerprint
        require(os.environ.get('DG_GUARDED')=='1','use gpu_guard')
        root=Path(os.environ['DG_DE_GPU']).resolve()
        receipt=Receipt(root)
        guard=Guard(root)
        guard.metadata.update(cpu_only=False,gpu=receipt.meta,driver=fingerprint([__file__,'gpu_runtime.py']))
    else:
        root=DATA/'LD01';guard=Guard(root)
        require(jax.default_backend()=='cpu' and jax.config.x64_enabled,'x64 cpu only')
    require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=example,text=True).strip()==UPSTREAM,'source pin')
    require(subprocess.run(['git','diff','--quiet','HEAD','--','examples','lensgopt'],cwd=example.parent).returncode==0,'clean tree')
    fp=example/'double-gauss-de-example.ipynb'
    notebook=json.loads(fp.read_text())
    fields=notebook['cells'][9]
    lines=''.join(''.join(v.get('text',[])) for v in fields['outputs'] if v.get('name')=='stdout')
    require('24240' in lines and '0.11180708' in lines,'unknown DE snapshot')
    m=de.DoubleGaussObjective()
    if GPU_RUN:m._f_loss=receipt.wrap('DE_scalar',m._f_loss)
    lo,hi=m.bounds();iv=np.zeros(m.n_theta,dtype=bool);iv[m.integer_indices]=True
    q,g=m.init_from_templates()
    init=m.pack_theta(q,g)
    template=m.objective_theta(init)
    require(f'{template:.8f}'=='0.00055854','unexpected template')
    n=24240;t=process_time();b=perf_counter()
    config=dict(template=template,target=m.cnst.target_effective_focal_length,
                seed=42,maxiter=100,popsize=10,polish=False,workers=1,integer=m.integer_indices,
                version=scipy.__version__,jax=jax.__version__,code=UPSTREAM,hash=hashlib.sha256(fp.read_bytes()).hexdigest(),
                example_hash=hashlib.sha256(Path(de.__file__).read_bytes()).hexdigest(),**guard.metadata)
    if (root/'config.json').exists():require(config==read(root/'config.json'),'cache identity')
    save(root/'config.json',config)
    data=np.zeros((n,25));nprev=0
    tape=root/'cache.npz'
    if tape.exists():
        a=np.load(tape,allow_pickle=False)['a']
        nprev=len(a);data[:nprev]=a
    history=[];used=0
    def value(x):
        nonlocal used
        if used<nprev:
            require(np.array_equal(x,data[used,:24]),'DE inputs diverged')
            r=float(data[used,-1])
        else:
            r=m.objective_theta(x)
            data[used,:24]=x;data[used,-1]=r
        used+=1
        if used%240==0:
            k=int(np.nanargmin(data[:used,24]))
            h=dict(evaluations=used,minimum=data[k,24],at=k,cpu=process_time()-t,wall=perf_counter()-b)
            history.append(h)
            if used%2400==0 or used==n:
                print(used,h['minimum'],round(h['cpu'],2),flush=True)
                with (root/'cache.tmp').open('wb') as f:np.savez_compressed(f,a=data[:used])
                (root/'cache.tmp').replace(tape)
                save(root/'progress.json',history)
            if GPU_RUN and used%2400==0:receipt.sync()
            if not GPU_RUN:guard.tick(used,n)
        return r
    res=differential_evolution(value,bounds=list(zip(lo,hi)),integrality=iv,maxiter=100,popsize=10,seed=42,polish=False,workers=1)
    train=process_time()-t
    ans=m.project_theta(np.asarray(res.x,dtype=float),lb=lo,ub=hi)
    best=m.objective_theta(ans)
    y=dict(q=ans[:m.n_x],ids=np.rint(ans[m.n_x:]).astype(int),free=False,f=CODE_F,F=best)
    save(root/'candidates.json',dict(de=y))
    save(root/'result.json',dict(**y,nfev=res.nfev,nit=res.nit,status=res.message,search_cpu=train,search_wall=perf_counter()-b,
          saved_F=0.11180708,gap=best-.11180708,matches_display=(f'{best:.8f}'=='0.11180708'),reused=nprev,
          num_nonfinite=int(np.sum(~np.isfinite(data[:used,-1])))))
    if GPU_RUN:
        receipt.sync()
        require(receipt.counts['DE_scalar']['designs']==res.nfev-nprev+2,'DE actual count')
    print('DE',res.nfev,res.nit,best,f'{best:.8f}'=='0.11180708',flush=True)
if __name__=='__main__':run()
