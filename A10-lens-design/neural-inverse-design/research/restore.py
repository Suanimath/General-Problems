"""Run from pinned upstream checkout. Use only locally created trusted checkpoint directories."""
import sys,os,time,inspect,pickle,json,hashlib,subprocess
from pathlib import Path
from guard import check
start=time.monotonic()
out=Path(sys.argv[1]).resolve()
steps=int(sys.argv[2])
backend=sys.argv[3]
assert backend in ('cpu','cuda') and steps>0 and __debug__
gpu=backend=='cuda'
out.mkdir(exist_ok=True)
assert not (out/'meta.json').exists()
check(out,0,steps,0,gpu)
os.environ.update(JAX_PLATFORMS=backend,JAX_ENABLE_X64='1',XLA_PYTHON_CLIENT_PREALLOCATE='false')
sys.path.insert(0,os.getcwd())
import jax,numpy as np
from mcmc import gradient_restore as gr
from dlt import primary_sample_space as pss
assert jax.devices()[0].platform==('gpu' if gpu else 'cpu')
rev=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()
assert rev=='16c6dd6c0db7067120a92a368df47be5459c7331'
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'])
assert hashlib.sha256(Path('data/double_gauss_50mm/US03560079.zmx').read_bytes()).hexdigest()=='edd81c629e3996b71adb960575b549f16f107a0a50f827c23b72abe45257c858'
stamp=(rev,steps,backend,jax.__version__,jax.devices()[0].device_kind,hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
file=out/'state.pkl'
names='cur_state best_state reservoir reservoir_idx tour_key noise_key render_key tour_hist loss_hist chain_hist reservoir_hist ideal_tour_constant num_negative_regen_rates last_regen_iter time_hist lens'.split()
rows=[]
offset=0
first=0
if file.exists():
    with file.open('rb') as f:
        old,rows,offset,saved=pickle.load(f)
    assert old==stamp or old==stamp[:-1]+('4d3e37b008705ea31364e31121edff303c7847578f7c30c34f28251bd79fc338',)  # migrate namespace-only fix
    first=len(rows)
def save(scope):
    i=scope['i']
    s=scope['cur_state']
    a=np.asarray(pss.normalized2lens(s.cur_state).toarray())
    j=float(-s.ray_log_den)
    if not np.isfinite(a).all() or not np.isfinite(j):
        raise ValueError('diverged')
    elapsed=offset+time.monotonic()-start
    rows.append(dict(step=i+1,loss=j,kind=scope['tour_step_info']['step_type'],lens=a.tolist(),seconds=elapsed))
    state={k:scope[k] for k in names}
    with file.with_suffix('.tmp').open('wb') as f:
        pickle.dump((stamp,rows,elapsed,state),f,protocol=5)
        f.flush()
        os.fsync(f.fileno())
    file.with_suffix('.tmp').replace(file)
    check(out,i+1,steps,elapsed,gpu)
    if i+1==int(os.getenv('PAUSE_AT','0')):
        raise SystemExit('intentional checkpoint test')
# Inject persistence at the outer-loop boundary only. Keep upstream dynamics unchanged.
src=inspect.getsource(gr.jump_restore)
loop='    for i in tqdm(range(nsteps)):'
assert src.count(loop)==src.count('        if log_callback:')==1
load='    if first:\n        '+','.join(names)+' = (saved[k] for k in names)\n        start_time -= time_hist[-1]\n'
src=src.replace(loop,load+'    for i in tqdm(range(first,nsteps)):').replace('        if log_callback:', '        save(locals())\n        if log_callback:')
ns=dict(vars(gr),names=names,save=save,first=first,saved=globals().get('saved'))
exec(src,ns)
gr.jump_restore=ns['jump_restore']
gr.render_chain_states=gr.plot_lens=lambda *a,**kw:None
sys.argv=['experiments/run_gradient_restore.py','--config','experiments/config.yaml','--out_folder',str(out),'--niters',str(steps),'--local_step_iters','20','--reservoir_size','5','--render_seed','1','--noise_seed','1']
import runpy
runpy.run_path(sys.argv[0],run_name='__main__')
(out/'steps.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
(out/'meta.json').write_text(json.dumps(dict(args=sys.argv,seconds=offset+time.monotonic()-start,stamp=stamp)))
