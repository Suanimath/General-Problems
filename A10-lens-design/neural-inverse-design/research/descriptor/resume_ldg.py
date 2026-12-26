"""Replay only completed, exact upstream jobs when resuming in a fresh directory.
No changes to the upstream source, sampling, probability update, or optimization.
Call via LDGPY with LDG_PRIOR=os.pathsep-separated prior run roots and LDG=checkout.
"""
import os,sys,runpy,subprocess,hashlib,shutil,json
from pathlib import Path
from base_dg import UPSTREAM,require
from lensgopt.optimization.ldg_ea.threading_env import apply_process_thread_limits
apply_process_thread_limits(1,override=True)
from lensgopt.optimization.ldg_ea.subprocess_executor import LDGEAWorkerExecutor
old=LDGEAWorkerExecutor._build_command
src=Path(os.environ['LDG']).resolve()
require(subprocess.check_output(['git','rev-parse','HEAD'],cwd=src,text=True).strip()==UPSTREAM,'upstream pin')
require(subprocess.run(['git','diff','--quiet','HEAD','--','lensgopt','examples'],cwd=src).returncode==0,'unmodified source')
prior=[]
for name in os.environ['LDG_PRIOR'].split(os.pathsep):
    p=Path(name).resolve()
    a=list(p.rglob('subprocess_io'))
    require(len(a)==1,'specify a single prior run directory')
    prior.append(a[0])
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def resume(self,cpu_group,input_path,output_path):
    for folder in prior:
        require(folder!=input_path.parent.resolve(),'reuse requires a new output directory')
        i=folder/input_path.name
        o=folder/output_path.name
        if not i.is_file() or not o.is_file():continue
        require(digest(input_path)==digest(i),'input mismatch on restart '+i.name)
        try:y=json.loads(o.read_text())
        except json.JSONDecodeError:continue
        j=json.loads(i.read_text())
        if j['mode']=='descriptor_search':
            a=j['payload']
            require(y['random_seed']==a['random_seed'] and y['descriptor']==a['descriptor']
                 and y['exported_descriptor']==a['descriptor'] and y['evaluations_used']<=a['maxfevals'],
                 'mismatched descriptor checkpoint')
        elif j['mode']=='metadata':
            require('descriptor_lower_bounds' in y and 'descriptor_upper_bounds' in y,'metadata')
        else:raise RuntimeError('unknown stage')
        shutil.copyfile(o,output_path)
        require(digest(o)==digest(output_path),'copy')
        with (output_path.parent/'reused.jsonl').open('a') as f:
            print(json.dumps(dict(input=i.name,input_sha256=digest(i),output_sha256=digest(o))),file=f)
        return [sys.executable,'-c','pass']
    return old(self,cpu_group,input_path,output_path)
if __name__=='__main__':
    LDGEAWorkerExecutor._build_command=resume
    runpy.run_path(str(src/'examples/ldg-ea-application/run_lens_ldgea_experiment.py'),run_name='__main__')
