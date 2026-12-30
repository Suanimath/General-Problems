"""All lightweight checks under one guarded process. No CUDA operations."""
import os
from pathlib import Path
def run():
    assert os.getenv('DEVICE_RMS')!='gpu'
    from d5gc_budget import report
    import d5gc_chart as chart
    import d5gc_target as target
    import d5gc_seeds as seeds
    for tag,fn in [('d5gc_split',lambda k:report(k,'1')),('d5gc_exact',chart.exact),
                   ('d5gc_chart',chart.verify),('d5gc_target',target.test)]:
        if not Path('runs/'+tag+'.json').exists():
            print('check',tag,flush=True);fn(tag)
    if not Path('runs/d5gc_seedA.json').exists():
        seeds.run('d5gc_seedA')
if __name__=='__main__':run()
