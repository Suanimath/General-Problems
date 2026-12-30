"""Run independent dual-grid audits under a single GPUQ thermal interlock."""
import sys,argparse
from pathlib import Path
import w6audit
from o6host import cp,pulse
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('states',nargs='+')
    a=p.parse_args()
    for tag in a.states:
        if not tag.startswith('w6') or '/' in tag:raise ValueError(tag)
        source=Path('runs')/(tag+'.json')
        report=Path('runs')/('w6audit_'+tag+'.json')
        dest=Path('runs')/(tag+'.optiland.json')
        if dest.exists() or report.exists():raise FileExistsError(tag)
        sys.argv=['w6audit.py',str(source),'--export',str(dest),'--dense','--fft-check',
                  '--compare','runs/w5_KWp3_check.json','--compare','runs/w6audit_pix1.json','-o',str(report)]
        w6audit.main()
        pulse(force=True)
        cp.get_default_memory_pool().free_all_blocks()
