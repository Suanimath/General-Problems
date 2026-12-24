"""Rescore a portable archive using the original, frozen JAX objective."""
import os,sys,json
from pathlib import Path
os.environ['JAX_PLATFORMS']='cpu'
sys.path.insert(0,os.getcwd())
import jax
import numpy as np
import jax.numpy as jnp
from dlt import experiment_utils as eu,primary_sample_space as pss
from mcmc import gradient_restore as gr
jax.config.update('jax_enable_x64',True)
p=Path(sys.argv[1])
data=json.loads(p.read_text())
args=eu.load_config_parser().parse_args(['--config','experiments/config.yaml','--niters',str(data['steps'])])
params=gr.restore_params_from_args(args)
lens=eu.load_lens_file(gr.get_zemax_reservoir_files('50mm')[0],8)
def normalize(l):
    return pss.lens2normalized(l,params['kchar'],params['tchar'])
ref=pss.normalized2lens(gr.retract_lens(normalize(lens),params))
np.testing.assert_allclose(ref.toarray(),data['history'][0]['lens'],atol=1e-12,rtol=0)
objective=jax.jit(eu.create_objective_function_from_args(args,ref))
key=jax.random.PRNGKey(1)
result=[]
for row in data['history']+data['pool']:
    a=jnp.array(row['lens'])
    x=normalize(pss.Lens(pss.homogenize_lens(a,24),len(a)))
    j,aux=objective(x,key)
    result.append(dict(loss=float(j),error=abs(float(j)-row['loss']),
                       **{k:float(aux[k]) for k in ['spot','thru','focal','thick']}))
p.with_suffix('.replay.json').write_text(json.dumps(result,allow_nan=False))
print('count',len(result),'max error',max(r['error'] for r in result))
assert all(r['error']<1e-8 for r in result)
