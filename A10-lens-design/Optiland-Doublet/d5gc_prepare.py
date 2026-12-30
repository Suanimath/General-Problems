"""Guarded serial preparation, individual checkpoints survive interruption."""
from pathlib import Path
import sys,traceback
from d5gc_buch import test as book
from d5gc_proposals import test as seeds
from d5gc_historic import run as historic
from d5gc_source import run as catalog
from d5gc_expert import run as original
def single(*steps):
    for task in steps:
        print('prepare',task,flush=True)
        if task=='catalog':
            if not Path('runs/d5gc_source.json').exists():catalog()
        elif task=='book':book()
        elif task=='seeds':seeds()
        elif task=='thin':
            from d5gc_thin import test
            test()
        elif task=='block':
            from d5gc_block import test
            test()
        elif task=='tensor':
            from d5gc_tensor import test
            test(broad='1')
        elif task=='mixed':
            from d5gc_crossmap import test
            test(broad='1')
        elif task=='historic':historic()
        elif task=='examples':
            for key in ('r3fit90103','d5_bestApex'):
                name='d5gc_expert_'+key
                if not Path('runs/'+name+'.json').exists():original(name,key)
        else:raise ValueError(task)
def run(*steps):
    failed=[]
    for step in steps:
        try:single(step)
        except Exception:
            failed.append(step)
            traceback.print_exc()
    if failed:raise RuntimeError(('Resume these steps',failed))
if __name__=='__main__':run(*sys.argv[1:])
