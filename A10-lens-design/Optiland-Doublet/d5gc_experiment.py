"""Guarded, single-process driver for catalog preparation and frozen cohorts.

Never relaunch an active worker. A terminated worker may resume the same
stage: each completed arm has its own immutable per-run checkpoint.
"""
from pathlib import Path
import sys,traceback
from d5gc_prepare import run as prepare
from d5gc_expert import run as original
from d5gc_match import execute,MAIN_ARMS,KEYS,inputs
from d5gc_matchreport import run as report
from d5gc_readout import render

def matched(tag,keys,seeds,arms,size,cap):
    if not Path('runs/'+tag+'.json').exists():
        execute(tag,keys,seeds,arms,size,cap)
    else:
        import json
        cfg=json.loads(Path('runs/'+tag+'.json').read_bytes())['config']
        assert cfg['inputs']==inputs()
        assert cfg['arms']==(MAIN_ARMS if arms=='all' else arms.split(','))
        assert cfg['keys']==(KEYS if keys=='all' else keys.split(','))
        assert cfg['seeds']==[int(k)for k in seeds.split(',')]
        assert cfg['size']==int(size) and cfg['seconds']==float(cap)
    report(tag,'1')
    render(tag)
def run(*tasks):
    for task in tasks:
        print('stage',task,flush=True)
        if task=='theory':
            prepare('thin','block','tensor')
        elif task=='radial':
            from d5gc_block import test as block_test
            from d5gc_tensor import test as tensor_test
            block_test('d5gc_backtrack')
            tensor_test('d5gc_radial','1')
        elif task=='holdout':
            from d5gc_holdout import run as check_archive
            check_archive()
        elif task=='historytable':
            from d5gc_histreport import run as summarize
            summarize()
        elif task=='mixed':
            from d5gc_crossmap import test
            test(broad='1')
        elif task=='cold':
            for key in ('r3fit90172','r3fit90103','d5_bestApex'):
                tag='d5gc_fullGE_'+key
                if not Path('runs/'+tag+'.json').exists():
                    original(tag,key,'full')
        elif task=='pilot':
            matched('d5gc_pilot','r3fit90172','89393','all','64','.35')
        elif task=='testcross':
            matched('d5gc_testcross','r3fit90172','89393','T,BD,LD,X,XD,XX,XXD,XXE,XXED','64','.35')
        elif task=='cross':
            matched('d5gc_crossfit','all','89393,99211,106661,109531,113127','T,BD,BED,ES,LD,LED,X,XD,XX,XXD,XXE,XXED','96','1.5')
        elif task=='paired':
            matched('d5gc_paired','all','89393,99211,106661,109531,113127','all','96','1.5')
        elif task=='broad':
            matched('d5gc_broad','all','89393,99211,106661','T,B,BD,BE,BED,E,ES,SD,LD,LED','0','3')
        else:
            prepare(task)
if __name__=='__main__':run(*sys.argv[1:])
