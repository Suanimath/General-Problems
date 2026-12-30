"""Signed rear sphere centre, including the V_rear,local = 0 chart.
All inverse optics, branch selection and checks are CUDA FP64. GPUQ only.
"""
import argparse
from functools import lru_cache
from pathlib import Path
from d6branch import once, SHIFTS, BIASES
from d6split import Split, background, section, EXTRA_FLAGS
from d6axial import Axial
from d6height import cp, runjob

CENTRES=('reference','0','-1','1','-2','2','-4','4','-6','6','-10','10','-20','20')


@lru_cache(None)
def lib(shift,bias,primary,centre):
    if shift not in SHIFTS or bias not in BIASES or primary not in ('sum','split') or centre not in CENTRES:
        raise ValueError('Choose a predefined target')
    sign=Path('d6sign.cu').read_text()
    height=Path('d6height.cu').read_text()
    axial=Path('d6axial.cu').read_text()
    atlas=Path('d6gpu_atlas.cu').read_text()
    branch=Path('d6branch.cu').read_text()
    front=branch[:branch.index('    DHD bool rear(')]
    front=once(front,'double axis,f;','double axis,f,centre;')
    front=once(front,'axis=S[7];','axis=S[7];centre=S[6]+1./S[3];')
    check=branch[branch.index('// Independent check:'):]
    # Replace just the negative-first synthetic test. Radius -16 and
    # thickness 16 are exact in binary to exercise the linear chart.
    check=once(check,'-.008,20.,9.,15.,80.','-.0625,20.,9.,16.,80.')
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
        'constexpr bool BRANCH_USE_REF='+('true;' if centre=='reference' else 'false;'),
        'constexpr double BRANCH_CENTRE='+('0;' if centre=='reference' else centre+';'),
        front,Path('d6branch_center.cu').read_text(),check,
        axial[axial.index('DHK void intervalsDH'):],
        tail,atlas[atlas.index('extern "C" __global__ void atlas_finish'):]
    ])
    return cp.RawModule(code=code,backend='nvrtc',options=EXTRA_FLAGS)


class Center(Axial):
    @classmethod
    def get_function(cls,key):
        if key.endswith('DH') or key=='atlas_finish':
            a=cls.options
            return lib(a.shift,a.bias,a.primary,a.center).get_function(key)
        return Split.get_function(key)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--seed',type=int,default=18)
    p.add_argument('--primary',choices=['sum','split'],default='sum')
    p.add_argument('--shift',choices=SHIFTS,default='0',help='target input shear in mm')
    p.add_argument('--bias',choices=BIASES,default='0',help='front V perturbation in mm')
    p.add_argument('--center',choices=CENTRES,default='0',help='rear centre relative to third vertex, mm')
    f=p.add_mutually_exclusive_group()
    f.add_argument('--check',action='store_true')
    f.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not a.name.startswith('d6gpu') or '/' in a.name or a.pairs<1 or a.seed<0:
        raise ValueError('Use an unused d6gpu tag, positive number of starts and nonnegative seed')
    for suffix in ('.json','.partial'):
        path=Path('runs',a.name+suffix)
        if path.exists():raise FileExistsError(path)
    Center.options=a
    Center.experiment=dict(
        Axial.experiment,
        generator='front K,U,V and rear K,U constrained by signed rear sphere centre',
        compile_options=EXTRA_FLAGS,
        groups='anchor, primary or dual, matrix or finite',
        calibration=('primary_roots dual_roots minimum_condition relative_recovery '
                     'scaled_derivative_error synthetic_recovery transfer_and_root_error efl_mm').split(),
        fields=('finite matrix AC_center_error KUV_KU_error focus_F_minus_C root roots '
                'crown_first rays height_A').split(),
        geometry_domain=('t1,t2 >= 2 mm, gap >= 1e-6 mm, lengths < 50000 mm, '
                         '|curvatures| < 1/mm, .1 < A < 200, y nonzero'),
        conjugation='shift only changes targets, both physical stop choices are at the first vertex',
        bias_rule='V1 += bias, V2 determined by rear centre and power')
    runjob(a,Center)


if __name__=='__main__':
    main()
