"""Physical or reduced thickness at fixed d posterior height. GPUQ CUDA only."""
from d6axial import Axial,lib
from d6height import runjob,COUNTS
from d6split import Split
import argparse
class Band(Axial):
    experiment=dict(Axial.experiment,groups='anchor, fixed physical or fixed reduced lengths, before and after short correction',
       fields='after before d_error FC_error longitudinal_F_C root count crown_first rays boxes'.split(),
       calibration='physical_roots reduced_roots interpolation_relative_error recovery infinitesimal_error finite_identity W_F W_C'.split(),
       counts=[('box_or_root_truncation' if s=='second_root' else ('multiple' if s=='two_solutions' else s)) for s in COUNTS],
       geometry_domain='positive normalized heights, common air slope, entire d first column, exact paraxial F-C difference of the first row at d focus',
       sampling='same deterministic subset of ordered pairs for both sections, followed by shifted residue classes; q9 records visited boxes')
    @classmethod
    def get_function(cls,key):
        if key.endswith('DH') or key=='atlas_finish':
            return lib(rows=cls.config,refit=cls.refit,band=cls.band,prepack=cls.prepack).get_function(key)
        return Split.get_function(key)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--scale',nargs=4,type=float,metavar=('CT1','GAP','CT2','HEIGHT'),default=[1.,1.,1.,1.])
    p.add_argument('--box',nargs=4,type=float,default=[.22,1.35,-2.5,5.8])
    p.add_argument('--gc',type=float)
    p.add_argument('--modulus',type=int,default=64)
    p.add_argument('--prepack',action='store_true')
    p.add_argument('--match',help='require identical ranker output on the same sample')
    p.add_argument('--refit',type=int,choices=range(5),default=2)
    p.add_argument('--ceiling',type=float,default=.04)
    p.add_argument('--seed',type=int,default=311)
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--scan',action='store_true')
    p.add_argument('--survey',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--only',type=int,nargs='+',choices=range(4))
    a=p.parse_args()
    if a.only and not a.survey:raise ValueError('only for survey')
    if a.modulus<1 or a.seed<0 or min(a.scale)<=0:raise ValueError('range')
    Band.config=(1.,1.,1.,1.,0.,0.);Band.prepack=a.prepack
    if a.gc is not None:Band.config+=(a.gc,0.)
    Band.refit=(a.refit,a.ceiling);Band.band=(*a.scale,*a.box,a.modulus,a.seed)
    runjob(a,Band)
