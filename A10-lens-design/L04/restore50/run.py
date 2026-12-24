"""Run from the checked-out upstream root. Usage: python /path/run.py OUT [steps]."""
import hashlib, json, os, platform, runpy, subprocess, sys, time
from pathlib import Path
start = time.perf_counter()
out = Path(sys.argv[1]).resolve()
steps = int(sys.argv[2]) if len(sys.argv)>2 else 500
rev = subprocess.check_output(['git','rev-parse','HEAD'], text=True).strip()
assert rev == '16c6dd6c0db7067120a92a368df47be5459c7331'
assert not subprocess.check_output(['git','status','--porcelain','--untracked-files=no'])
files = list(Path('data/double_gauss_50mm').glob('*.zmx'))
assert len(files)==1 and hashlib.sha256(files[0].read_bytes()).hexdigest()=='edd81c629e3996b71adb960575b549f16f107a0a50f827c23b72abe45257c858'
os.environ['JAX_PLATFORMS']='cpu'
sys.path.insert(0,os.getcwd())
import jax
import numpy as np
from mcmc import gradient_restore as gr
from dlt import primary_sample_space as pss
out.mkdir(parents=True)
original = gr.jump_restore
def capture(i,state,info,best):
    lens = pss.normalized2lens(state.cur_state)
    row = dict(step=i+1, loss=float(-state.ray_log_den), kind=info['step_type'],
               lens=np.asarray(lens.toarray()).tolist(), seconds=time.perf_counter()-start)
    with (out/'steps.jsonl').open('a') as f:
        print(json.dumps(row,allow_nan=False),file=f)
def wrapped(*args,**kwargs):
    return original(*args,**kwargs,log_callback=capture)
gr.jump_restore=wrapped
gr.plot_lens=gr.render_chain_states=lambda *a,**k:None
sys.argv=['experiments/run_gradient_restore.py','--config','experiments/config.yaml',
          '--out_folder',str(out),'--niters',str(steps),'--local_step_iters','20',
          '--reservoir_size','5','--render_seed','1','--noise_seed','1']
meta=dict(rev=rev, python=sys.version, platform=platform.platform(),jax=jax.__version__,
          devices=str(jax.devices()),args=sys.argv.copy())
runpy.run_path(sys.argv[0],run_name='__main__')
meta['seconds']=time.perf_counter()-start
(out/'meta.json').write_text(json.dumps(meta,indent=2))
