"""Reuse the D6 Laurent+atlas CUDA module or request NVRTC's low-overhead mode.

One invocation serves exactly one GPU experiment. All arithmetic flags and
all real-ray kernels are the same within a matched pair. The NVRTC mode is
recorded; it affects compilation and potentially throughput, not the merit.
"""
from pathlib import Path
import argparse

def main():
    p=argparse.ArgumentParser()
    p.add_argument('case',choices=['laurent','atlas','move'])
    p.add_argument('name')
    p.add_argument('--fast',choices=['off','min','mid','max'],default='off')
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--mode',choices=['smoke','full','wide'],default='full')
    p.add_argument('--steps',type=int,default=9)
    p.add_argument('--stages',type=int,default=5)
    p.add_argument('--polish',type=int,default=20)
    a=p.parse_args()
    if not a.name.startswith('d6gpu') or '/' in a.name:raise ValueError(a.name)
    if Path('runs',a.name+'.json').exists():raise FileExistsError(a.name)
    import d6gpu as base
    if a.fast!='off':
        base.FLAGS=(*base.FLAGS,'--Ofast-compile='+a.fast)
    print('NVRTC',base.FLAGS,flush=True)
    if a.case=='move':
        import d6move
        a.charts=d6move.CHARTS
        a.tiny=a.mode=='smoke'
        d6move.execute(a)
    else:
        import d6laurent
        if a.case=='laurent':
            a.pilot=a.mode=='smoke'
            d6laurent.main(a)
        else:
            import d6gpu_atlas
            # The Laurent unit includes every atlas and metering kernel.
            d6gpu_atlas.compiled=d6laurent.module
            d6gpu_atlas.main(a.name,a.mode)
if __name__=='__main__':main()
