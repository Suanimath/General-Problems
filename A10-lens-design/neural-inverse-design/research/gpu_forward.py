"""A single small objective call, no optimization. Run in the pinned upstream checkout."""
from pathlib import Path
import os,sys,time,json,subprocess
from guard import sample
os.environ.update(JAX_PLATFORMS='cuda',JAX_ENABLE_X64='1',XLA_PYTHON_CLIENT_PREALLOCATE='false')
sys.path.insert(0,os.getcwd())
assert subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip()=='16c6dd6c0db7067120a92a368df47be5459c7331'
before=sample()
assert before['temp']<75 and before['free_MiB']>8192 and before['ram_free_GiB']>6
import jax
from dlt import experiment_utils as eu,primary_sample_space as pss
from mcmc import gradient_restore as gr
t=time.perf_counter()
args=eu.load_config_parser().parse_args(['--config','experiments/config.yaml','--niters','500'])
p=gr.restore_params_from_args(args)
a=eu.load_lens_file(gr.get_zemax_reservoir_files('50mm')[0],8)
x=gr.retract_lens(pss.lens2normalized(a,p['kchar'],p['tchar']),p)
loss,aux=jax.jit(eu.create_objective_function_from_args(args,pss.normalized2lens(x)))(x,jax.random.PRNGKey(1))
loss.block_until_ready()
data=dict(before=before,after=sample(),seconds=time.perf_counter()-t,device=str(loss.device),dtype=str(loss.dtype),loss=float(loss))
print(data)
assert loss.device.platform=='gpu' and str(loss.dtype)=='float64' and abs(float(loss)-.7224633476126415)<1e-8
(Path(__file__).parent/'results/G01.json').write_text(json.dumps(data))
