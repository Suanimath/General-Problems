"""Execute Teh et al.'s upstream example with monitoring and outer-boundary checkpoints.

No source, loss function, optical model or transition kernel is edited.
Checkpoints are private to the crash recovery workspace and never distributed.
"""
from pathlib import Path
import sys, os, time, runpy, json, platform, hashlib, subprocess, inspect, pickle, resource
import importlib.metadata
begin=time.monotonic()
root=Path(__file__).resolve().parent
src=root/'.work/source'
mode,name,steps,phase=sys.argv[1:]
nsteps=int(steps)
gpu=mode=='cuda'
assert __debug__ and mode in ('cpu','cuda') and os.environ['JAX_PLATFORMS']==mode
assert not gpu or os.environ['GPUQ_JOB_ID']
assert os.sched_getaffinity(0)=={20} and os.nice(0)>=15
assert nsteps>0 and name==Path(name).name
out=root/'runs'/name
check=root/'.work'/('private_'+name)
check.mkdir(0o700,exist_ok=True)
assert check.stat().st_uid==os.getuid() and check.stat().st_mode&0o077==0 and not check.is_symlink()
checkpoint=check/'worker.pkl'
digest=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
os.chdir(src)
sys.path.insert(0,str(src))
sys.path.insert(1,str(root.parent))
commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
assert commit=='16c6dd6c0db7067120a92a368df47be5459c7331'
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'])
zmx,=Path('data/double_gauss_50mm').glob('*.zmx')
assert digest(zmx)=='edd81c629e3996b71adb960575b549f16f107a0a50f827c23b72abe45257c858'
if phase!='opt':
    sys.argv=[str(root/'post.py'),mode,str(out),phase]
    runpy.run_path(sys.argv[0],run_name='__main__')
    sys.exit(0)
assert not (out/'meta.json').exists(), 'completed run'
out.mkdir(parents=True,exist_ok=True)
import jax, numpy as np, jaxlib
from mcmc import gradient_restore as gr
from dlt import primary_sample_space as pss
dev,=jax.devices()
assert dev.platform==('gpu' if gpu else 'cpu')
assert jax.__version__==jaxlib.__version__=='0.5.3'
stamp=(commit,digest(zmx),digest(Path('experiments/config.yaml')),mode,nsteps,dev.device_kind,
       jax.__version__,jaxlib.__version__,digest(Path(__file__)))
print('restore device, version and input',stamp,flush=True)
# On each completed outer step save an atomic snapshot, including optimizer states,
# JAX PRNG keys, the chain and reservoir. Only local restarts use this snapshot.
names=('cur_state best_state reservoir reservoir_idx tour_key noise_key render_key tour_hist '
       'loss_hist chain_hist reservoir_hist ideal_tour_constant num_negative_regen_rates '
       'last_regen_iter time_hist lens').split()
rows=[]
saved={}
first=0
offset=cpu_offset=0
if checkpoint.exists():
    assert not checkpoint.is_symlink()
    with checkpoint.open('rb') as f:
        old,rows,saved,offset,cpu_offset,attempts=pickle.load(f)
    assert old==stamp
    first=len(rows)
    print('restored',first,flush=True)
else:
    attempts=[]
attempts.append(dict(first=first,job=os.getenv('GPUQ_JOB_ID'),began_utc=time.strftime('%FT%TZ',time.gmtime())))
duty=float(os.getenv('RMS_DUTY','1'))
assert 0<duty<=1
if gpu:assert duty<=0.3
last=time.monotonic()

def log_callback(i,state,info,best):
    global last
    assert i==len(rows)
    scope=inspect.currentframe().f_back.f_locals
    a=state.cur_state.data
    assert a.dtype==state.ray_log_den.dtype==np.float64 and a.device==state.ray_log_den.device==dev
    new_state=scope['new_state']
    oldval=float(-state.ray_log_den)
    lens=np.asarray(pss.normalized2lens(state.cur_state).toarray())
    assert np.isfinite(lens).all() and np.isfinite(oldval)
    row=dict(step=i+1,loss=oldval,kind=info['step_type'],lens=lens.tolist(),seconds=offset+time.monotonic()-begin,
             cpu_s=cpu_offset+time.process_time(),local_loss=float(-new_state.ray_log_den),
             killing=float(info['killing_rate']),regen=info.get('regen_type'),jump=info.get('jump_type'),
             jump_ok=bool(info['jump_aux']['mutate_success']) if 'jump_aux' in info else None)
    for key in ('killing','local_loss'):
        if not np.isfinite(row[key]):row[key]=str(row[key])
    rows.append(row)
    with (out/'steps.jsonl').open('a') as f:
        print(json.dumps(row,allow_nan=False),file=f)
    if i<4 or (i+1)%5==0 or i+1==nsteps:
        payload={k:scope[k] for k in names}
        tmp=check/'next.pkl'
        with tmp.open('wb') as f:
            pickle.dump((stamp,rows,payload,row['seconds'],row['cpu_s'],attempts),f,protocol=5)
            f.flush()
            os.fsync(f.fileno())
        tmp.replace(checkpoint)
        print('outer',i+1,row['kind'],row['loss'],row['seconds'],row['cpu_s'],flush=True)
    # Throttle only between outer updates. Do not count compile or guard suspension
    # as time spent in GPU kernels. Independent thermal interlocks stay active.
    if gpu:time.sleep((1/duty-1)*min(1.,time.monotonic()-last))
    last=time.monotonic()

original=gr.jump_restore
if first:
    # A crash can leave at most four completed callbacks after the snapshot.
    # Duplicated suffix is retained as evidence but is excluded from the trajectory.
    prev=(out/'steps.jsonl').read_bytes()
    (out/('attempt_%02d.jsonl'%len(attempts))).write_bytes(prev)
    (out/'steps.jsonl').write_text(''.join(json.dumps(row,allow_nan=False)+'\n' for row in rows))
    # Redirect only loop entry and the state to recover the exact outer boundary.
    code=inspect.getsource(original)
    loop='    for i in tqdm(range(nsteps)):'
    assert code.count(loop)==1
    entry='    '+','.join(names)+' = (snapshot[k] for k in restore_keys)\n'
    entry+='    start_time -= time_hist[-1]\n    for i in tqdm(range(first,nsteps)):'
    namespace=dict(vars(gr),first=first,restore_keys=names,snapshot=saved)
    exec(code.replace(loop,entry),namespace)
    original=namespace['jump_restore']
elif (out/'steps.jsonl').exists():
    raise RuntimeError('interrupted before first snapshot, use a fresh directory')
def run(*a,**kw):
    assert kw['nsteps']==nsteps and kw['params']['local_step_iterations']==20
    return original(*a,**kw,log_callback=log_callback)
gr.jump_restore=run
gr.render_chain_states=gr.plot_lens=lambda *a,**k:None
sys.argv=['experiments/run_gradient_restore.py','--config','experiments/config.yaml',
          '--out_folder',str(out),'--niters',str(nsteps),'--local_step_iters','20',
          '--reservoir_size','5','--render_seed','1','--noise_seed','1']
runpy.run_path(sys.argv[0],run_name='__main__')
assert len(rows)==nsteps
r=resource.getrusage(resource.RUSAGE_SELF)
nreg=sum(r['kind']=='regenerate' for r in rows)
nmu=sum(r['regen']=='mu0' for r in rows)
nmut=sum(r['jump_ok'] is not None for r in rows)
# Three initial loss_and_grad calls per entry, 20 per outer, one for each
# attempted mutation and one for each full-distribution restart.
ng=3*len(attempts)+20*nsteps+nmu+nmut
meta=dict(args=sys.argv,seconds=offset+time.monotonic()-begin,cpu_s=cpu_offset+time.process_time(),
          maxrss_kib=r.ru_maxrss,attempts=attempts,stamp=stamp,device=dev.platform,fp64=jax.config.x64_enabled,
          python=platform.python_version(),platform=platform.platform(),regens=nreg,mu0=nmu,jumps=nmut,
          jump_fail=sum(row['jump_ok'] is False for row in rows),nominal_gradient=ng,
          nominal_ray_starts=5000*ng,duty=duty,dependencies={k:importlib.metadata.version(k) for k in
          ('jax','jaxlib','numpy','scipy','optax','equinox','lineax','optimistix','opencv-python')})
(out/'meta.json').write_text(json.dumps(meta,indent=2))
print('complete',json.dumps(meta),flush=True)
