"""Small, serially checkpointed theory and inversion checks, CPU only."""
import sys,traceback
from pathlib import Path
from d5gc_match import check_runtime
def run(*tasks):
    check_runtime()
    failed=[]
    for task in tasks:
        print('step',task,flush=True)
        try:
            if task in ('pilot','testcross','holdout','cold','paired','cross','broad'):
                from d5gc_experiment import run as experiment
                experiment(task)
            elif task=='cubic':
                from d5gc_principal import test
                test()
            elif task=='roots':
                from d5gc_cubiccert import run as branches
                branches()
            elif task=='criterion':
                from d5gc_reversal import run as check
                check()
            elif task=='bound':
                from d5gc_chrombound import run as build
                build()
                build(restore='1')
            elif task=='test':
                from d5gc_principalrace import execute
                execute()
            elif task=='large':
                from d5gc_principalrace import execute
                execute('d5gc_principalbroad','all','89393,99211,106661',
                         'T,ES,B,BD,BP,BDP,LD,LP,LDP,XXD,XXP,XXDP,XXED,XXEDP','0','2')
            else:raise ValueError(task)
        except Exception:
            failed.append(task)
            traceback.print_exc()
    if failed:raise RuntimeError(('Resume these tasks',failed))
if __name__=='__main__':run(*sys.argv[1:])
