"""Bounded W6 structural probes, sharing a single GPUQ context and interlocks.
No CPU sorting or scoring. Each sub-study writes to a different result file.
"""
from pathlib import Path
import sys
from o6host import cp,pulse
import w6move,w6guide,w6dual

if __name__=='__main__':
    checks=[
       (w6dual,'w6d01',['--source','KWp3','zP1','--profile','front','--rounds','8','--keep','2']),
       (w6move,'w6pupil01',['--source','KWp3','KTp2','s4ash','--survey','--stages','4',
                          '--sides','6','4','7','8']),
       (w6guide,'w6airABCD',['--source','KWp3','KTp2','s4ash','--survey','--air','--abc','1']),
       (w6guide,'w6airPower',['--source','KWp3','KTp2','s4ash','--survey','--air','--abc','0'])]
    for study,label,options in checks:
        out=Path('runs')/(label+'.json')
        if out.exists():raise FileExistsError(out)
        sys.argv=[study.__name__+'.py',*options,'--out',str(out)]
        print('study',sys.argv,flush=True)
        study.main()
        pulse(force=True)
        cp.get_default_memory_pool().free_all_blocks()
