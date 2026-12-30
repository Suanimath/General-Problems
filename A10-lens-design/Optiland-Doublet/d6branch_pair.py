"""Matched glass pairs, fixed launch plan, joint catalogue bill, CUDA FP64.
Run only from the shared GPUQ launcher. No optical arithmetic on the host.
"""
import argparse
from functools import lru_cache
from pathlib import Path

import d6height as runner
from d6branch import once, SHIFTS, BIASES
from d6branch_center import CENTRES
from d6axial import Axial
from d6split import Split, background, section, EXTRA_FLAGS
from d6gpu import cp, launch, pulse, host
from d6gpu_atlas import finish as original_finish

ARMS={'shear':('0','full, zero shift','full, requested shift'),
      'full-center':('1','full','specified centre'),
      'center':('2','archived centre','specified centre')}
COUNTS=('ordered_pairs excluded_anchors roots_A restored_A rays_A transmitted_A valid_A '
        'roots_B restored_B rays_B transmitted_B valid_B common_positions common_crown_first '
        'only_A only_B lower_seed_B lower_seed_A').split()
METRICS=('paired_starts feasible_A feasible_B only_A only_B both_feasible '
         'B_lower A_lower ties sum_B_minus_A').split()


@lru_cache(None)
def lib(contrast,shift,bias,primary,center):
    if shift not in SHIFTS or bias not in BIASES or primary not in ('sum','split') or center not in CENTRES:
        raise ValueError('Choose a predefined target')
    mode=ARMS[contrast][0]
    sign=Path('d6sign.cu').read_text()
    height=Path('d6height.cu').read_text()
    axial=Path('d6axial.cu').read_text()
    atlas=Path('d6gpu_atlas.cu').read_text()
    b=Path('d6branch.cu').read_text()
    full=b[:b.index('DHD double restore6B')]
    full=once(full,'double axis,f;','double axis,f,centre;')
    full=once(full,'axis=S[7];','axis=S[7];centre=S[6]+1./S[3];')
    full=once(full,'HD_LEDGER=14','HD_LEDGER=18')
    alt=section(b,'struct DHGeometry','    DHD bool rear(')
    alt=once(alt,'struct DHGeometry {','struct DHCenter6B {\n    bool keep_reference;')
    alt+=Path('d6branch_center.cu').read_text()
    alt=once(alt,'same||BRANCH_USE_REF','same||keep_reference')
    acheck=b[b.index('DHD double restore6B'):]
    acheck=once(acheck,'DHK void referenceDH','DHD void referenceFull6B')
    bcheck=acheck.replace('DHGeometry','DHCenter6B').replace('restore6B','restoreCenter6B')
    bcheck=once(bcheck,'DHCenter6B h;','DHCenter6B h;h.keep_reference=true;')
    bcheck=once(bcheck,'referenceFull6B','referenceCenter6B')
    bcheck=once(bcheck,'-.008,20.,9.,15.,80.','-.0625,20.,9.,16.,80.')
    merit=section(height,'DHD bool equalDH','DHK void enumerateDH')
    merit=once(merit,'F.space(r.axis);C.space(r.axis);','F.space(S[7]);C.space(S[7]);')
    pick=height[height.index('DHK void pickDH'):]
    pick=once(pick,'s[7]-r.M.a*r.f','s[7]-h.A*r.f')
    pick=once(pick,'q[9]=h.low','q[9]=h.A')
    pick=once(pick,'DHGeometry h;int num=h.solve(r,state+16*b,base+6*b,g,id%2);',
                    'PairInverse6B h;int num=h.solve(r,base+6*b,g,id%2,group);')
    pick=once(pick,'int*slot,double*record,int*bad){',
              'int*slot,double*record,int*bad,const int*prefix,const int*packed){')
    pick=once(pick,'''for(int block=t;block*L<n2;block+=128){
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
        'constexpr double BRANCH_CENTRE='+('0;' if center=='reference' else center+';'),
        'constexpr int MODE6B='+mode+';',
        full,alt,acheck,bcheck,merit,
        Path('d6branch_pair.cu').read_text(),
        axial[axial.index('DHK void intervalsDH'):],
        pick,atlas[atlas.index('extern "C" __global__ void atlas_finish'):]
    ])
    return cp.RawModule(code=code,backend='nvrtc',options=EXTRA_FLAGS)


class Paired(Axial):
    @classmethod
    def get_function(cls,key):
        if key.endswith('DH') or key=='atlas_finish':
            a=cls.options
            return lib(a.contrast,a.shift,a.bias,a.primary,a.center).get_function(key)
        return Split.get_function(key)


def paired_finish(L,X,G,I,S,A,val,status):
    out=original_finish(L,X,G,I,S,A,val,status)
    report=cp.empty((4,len(METRICS)))
    bad=cp.zeros(1,cp.int32)
    launch('compareDH',(4,),1,L,I,A,val,status,report,bad)
    pulse()
    if bad.get().item():raise RuntimeError('GPU detected unequal paired glass IDs')
    out[-1]['paired_screen']=[dict(zip(METRICS,r)) for r in host(report)]
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('name')
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--seed',type=int,default=18)
    p.add_argument('--primary',choices=['sum','split'],default='sum')
    p.add_argument('--shift',choices=SHIFTS,default='0')
    p.add_argument('--bias',choices=BIASES,default='0')
    p.add_argument('--contrast',choices=tuple(ARMS),default='center')
    p.add_argument('--center',choices=[c for c in CENTRES if c!='reference'],default='0')
    f=p.add_mutually_exclusive_group()
    f.add_argument('--check',action='store_true')
    f.add_argument('--scan',action='store_true')
    a=p.parse_args()
    if not a.name.startswith('d6gpu') or '/' in a.name or a.pairs<1 or a.seed<0:
        raise ValueError('Use an unused d6gpu tag, positive number of starts and nonnegative seed')
    for suffix in ('.json','.partial'):
        path=Path('runs',a.name+suffix)
        if path.exists():raise FileExistsError(path)
    Paired.options=a
    Paired.experiment=dict(
        Axial.experiment,
        generator='paired catalogue intersection, ranked by arithmetic mean of both finite screens',
        compile_options=EXTRA_FLAGS,arms=ARMS[a.contrast][1:],
        groups='anchor, primary or dual, arm A or B',
        calibration=('full_recovery center_recovery full_synthetic center_synthetic '
                     'scaled_derivative_error transfer_and_root_error minimum_condition efl_mm').split(),
        fields=('finite matrix AC_or_center_error response_error focus_F_minus_C root roots '
                'crown_first rays height_A').split(),
        geometry_domain='same initial thickness, curvature and height filters as d6branch and d6branch_center',
        interpretation='paired_screen compares jointly feasible solver values with 1e-9 ties, '
                       'final verifies the separately shortlisted rows from each arm')
    # Only adapt the labels and stage callback of this process. Reuse every
    # baseline timing, trace count, candidate checkpoint and audit.
    runner.COUNTS=COUNTS
    runner.finish=paired_finish
    runner.runjob(a,Paired)


if __name__=='__main__':
    main()
