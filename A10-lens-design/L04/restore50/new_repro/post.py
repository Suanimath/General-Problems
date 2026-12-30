"""Guarded independent archive audit or same-device objective replay."""
from pathlib import Path
import json,sys,os,time,runpy,unittest
import numpy as np
from verify import pack,audit
mode,out,phase=sys.argv[1:]
out=Path(out)
base=Path(__file__).resolve().parent
p=out/'archive.json'
meta=json.loads((out/'meta.json').read_text())
begin=time.monotonic()
def write(name,x):
    (out/name).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')

if phase=='verify':
    assert mode=='cpu'
    import test_verify
    result=unittest.TextTestRunner().run(unittest.defaultTestLoader.loadTestsFromModule(test_verify))
    assert result.wasSuccessful()
    data=pack(out)
    write(p.name,data)
    report=audit(data)
    write('archive.audit.json',report)
    sys.argv=[str(base.parent/'diagnose.py'),str(p)]
    runpy.run_path(sys.argv[0],run_name='__main__')
    diagnostics=json.loads((out/'archive.diagnostic.json').read_text())
    mac=[json.loads(line) for line in (base.parent/'mac-partial/steps.jsonl').read_text().splitlines()]
    comp=[]
    for row,prior in zip(data['history'][1:],mac):
        assert row['step']==prior['step']
        r=np.array(row['lens']);s=np.array(prior['lens'])
        comp.append(dict(step=row['step'],abs_loss=abs(row['loss']-prior['loss']),
                         same_action=row['kind']==prior['kind'],
                         max_abs_lens=float(abs(r-s).max()) if r.shape==s.shape else None))
    summary=dict(steps=data['steps'],regens=data['regens'],seconds=data['seconds'],
                 startup=report['start']['recorded'],pool_best=report['submitted']['recorded'],
                 last_loss=report['last_loss'],min_step=report['best_step'],
                 min_loss=report['history_min']['recorded'],max_abs_error=report['max_abs_error'],
                 independent_alerts=len(diagnostics),
                 newton_limit_error=max((x['residual'] for x in diagnostics),default=0.),
                 upstream_consistency='see archive.replay files',audit_s=time.monotonic()-begin,
                 mac_prefix_n=len(comp),first_mac_action_change=next((x['step'] for x in comp if not x['same_action']),None),
                 first_mac_loss_change_1e7=next((x['step'] for x in comp if x['abs_loss']>1e-7),None))
    write('mac.compare.json',comp)
    for tag in ('start','submitted','history_min'):
        q=report[tag];z=q['dense']['200']
        summary[tag]=dict(dense_rms_um=z['mean_um'],dense_max_um=z['worst_um'],
                          dense_mean_area_mm2=z['mean_area'],independent=q['independent']['loss'],geometry=q['geometry'])
    write('summary.json',summary)
    print(json.dumps(summary))
elif phase=='replay':
    import jax,jax.numpy as jnp
    from dlt import experiment_utils as eu,primary_sample_space as pss
    from mcmc import gradient_restore as gr
    jax.config.update('jax_enable_x64',True)
    dev,=jax.devices()
    assert dev.platform==('gpu' if mode=='cuda' else 'cpu')
    data=json.loads(p.read_text()) if p.exists() else pack(out)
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
    last=time.monotonic()
    for row in data['history']+data['pool']:
        a=jnp.array(row['lens'])
        x=normalize(pss.Lens(pss.homogenize_lens(a,24),len(a)))
        j,aux=objective(x,key)
        assert j.dtype==np.float64 and j.device==dev
        result.append(dict(loss=float(j),error=abs(float(j)-row['loss']),
                        **{k:float(aux[k]) for k in ['spot','thru','focal','thick']}))
        if mode=='cuda':
            time.sleep(min(.25,time.monotonic()-last)*(1/float(os.environ['RMS_DUTY'])-1))
            last=time.monotonic()
    write('archive.replay.'+mode+'.json',result)
    print('count',len(result),'peak error',max(r['error'] for r in result),dev,time.monotonic()-begin)
    assert all(r['error']<1e-8 for r in result)
else:
    raise ValueError(phase)
