"""Two-element dispersion forms. Dispatch from the enclosing o6submit.sh.
Only launch parameters, text assembly and file I/O on the host. Device kernels
carry out all optical arithmetic, catalogue filtering, ranking and auditing.
"""
from pathlib import Path
from functools import lru_cache
import argparse

from d6split import Split, background, section, EXTRA_FLAGS
from d6axial import Axial
from d6height import runjob, cp

# The command line selects literal source constants, without host arithmetic.
SHIFTS = ('0','0.5','-0.5','1','-1','3','-3','10','-10','25','-25','50','-50')
BIASES = ('0','0.25','-0.25','1','-1','4','-4','12','-12','30','-30','60','-60')


def once(s, old, new):
    if s.count(old)!=1:
        raise RuntimeError('Incompatible D6 framework near '+old)
    return s.replace(old,new)


@lru_cache(None)
def lib(shift,bias,primary):
    if shift not in SHIFTS or bias not in BIASES or primary not in ('sum','split'):
        raise ValueError('Choose a predefined target')
    sign=Path('d6sign.cu').read_text()
    height=Path('d6height.cu').read_text()
    axial=Path('d6axial.cu').read_text()
    atlas=Path('d6gpu_atlas.cu').read_text()
    # Use the same merit, ordered-pair enumeration, two rankers and optimizer
    # as d6height. A is no longer fixed. The initial detector follows A*f.
    tail=height[height.index('DHD bool equalDH'):]
    tail=once(tail,'F.space(r.axis);C.space(r.axis);','F.space(S[7]);C.space(S[7]);')
    tail=once(tail,'s[7]-r.M.a*r.f','s[7]-h.A*r.f')
    tail=once(tail,'q[9]=h.low','q[9]=h.A')
    tail=once(tail,'int*slot,double*record,int*bad){',
              'int*slot,double*record,int*bad,const int*prefix,const int*packed){')
    tail=once(tail,'''for(int block=t;block*L<n2;block+=128){
      int pair=block*L+(blockIdx.x+37*block+salt)%L;
      if(pair>=n2)continue;''','''int count=prefix[(n2+511)/512];
   for(int block=t;block*L<count;block+=128){
      int ix=block*L+(blockIdx.x+37*block+salt)%L;
      if(ix>=count)continue;
      int pair=packed[ix];''')
    code='\n'.join([
        background(),
        '#define FDEV __device__ __noinline__',
        '__device__ double pow2sg(double x){return x*x;}',
        section(sign,'FDEV double screen6sg','__device__ double hseq6'),
        'constexpr double BRANCH_SHIFT=('+shift+');',
        'constexpr double BRANCH_BIAS=('+bias+');',
        'constexpr bool BRANCH_SPLIT='+('true;' if primary=='split' else 'false;'),
        Path('d6branch.cu').read_text(),
        axial[axial.index('DHK void intervalsDH'):],
        tail,
        atlas[atlas.index('extern "C" __global__ void atlas_finish'):]
    ])
    return cp.RawModule(code=code,backend='nvrtc',options=EXTRA_FLAGS)


class Branch(Axial):
    @classmethod
    def get_function(cls,key):
        if key.endswith('DH') or key=='atlas_finish':
            return lib(cls.options.shift,cls.options.bias,cls.options.primary).get_function(key)
        return Split.get_function(key)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--seed',type=int,default=18)
    p.add_argument('--primary',choices=['sum','split'],default='sum')
    p.add_argument('--shift',choices=SHIFTS,default='0',help='input shear in mm')
    p.add_argument('--bias',choices=BIASES,default='0',help='front V perturbation in mm')
    f=p.add_mutually_exclusive_group()
    f.add_argument('--check',action='store_true')
    f.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not a.name.startswith('d6gpu') or '/' in a.name or a.pairs<1 or a.seed<0:
        raise ValueError('Use an unused d6gpu tag, positive number of starts and nonnegative seed')
    for suffix in ('.json','.partial'):
        path=Path('runs',a.name+suffix)
        if path.exists():raise FileExistsError(path)
    Branch.options=a
    Branch.experiment=dict(
        Axial.experiment,
        generator='full glass-index forms in a shared incident basis',
        compile_options=EXTRA_FLAGS,
        groups='anchor, primary or dual, matrix or finite',
        calibration=('primary_roots dual_roots minimum_condition relative_recovery '
                     'scaled_derivative_error synthetic_recovery transfer_and_root_error efl_mm').split(),
        fields=('finite matrix AC_error KUV_error focus_F_minus_C root roots '
                'crown_first rays height_A').split(),
        geometry_domain=('t1,t2 >= 2 mm, gap >= 1e-6 mm, lengths < 50000 mm, '
                         '|curvatures| < 1/mm, .1 < A < 200, no prior sign for h1 or h2'),
        conjugation='shift only changes targets, both real stop choices are at the first vertex',
        bias_rule='V1 += bias, V2 -= bias * delta_beta1 / delta_beta2; keeps primary form')
    runjob(a,Branch)


if __name__=='__main__':
    main()
