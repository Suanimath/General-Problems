"""Analytic projection of chromatic focus in a rear lens. GPUQ only."""
from d6height import runjob,COUNTS
from d6axial import Axial,lib
from d6split import Split
import argparse
class Affine(Axial):
    expansion=False
    experiment=dict(Axial.experiment,
        groups='anchor, unbounded affine stationary point or fixed t2 stationary cubic, before or after reclocking',
        fields='after before power_error affine_identity focus_F_minus_C root nroots crown_first rays height_A'.split(),
        calibration='n_LS n_t2 normalized_det relative_recovery infinitesimal_error finite_identity W_Fd W_Cd'.split(),
        counts=[('expanded_transmitted' if s=='second_root' else ('multiple' if s=='two_solutions' else s)) for s in COUNTS],
        geometry_domain='d focal plane, fixed first lens in reduced-power coordinates, fixed gap, nondegenerate rear plane',
        ranking_note='The affine projection uses paraxial F and C first rows. Ranking uses finite rays and one focus.')
    @classmethod
    def get_function(cls,key):
        if key.endswith('DH') or key=='atlas_finish':
            return lib(rows=cls.config,refit=cls.refit,affine=cls.affine,expander=cls.expansion).get_function(key)
        return Split.get_function(key)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--front',type=float,nargs=4,metavar=('BEND','T1','GAP','POWER'),default=[1.,1.,1.,1.])
    p.add_argument('--adapt',type=float,default=0.)
    p.add_argument('--t2',type=float,default=1.)
    p.add_argument('--minA',type=float,default=.585)
    p.add_argument('--residual',type=float,default=.00062)
    p.add_argument('--second',type=float,default=1.)
    p.add_argument('--sections',type=float,nargs=2,metavar=('RELATIVE_PETZVAL','RELATIVE_POST'))
    p.add_argument('--prism',type=float,nargs=3,metavar=('MIN_GAP_MM','MAX_GAP_MM','RIDGE'))
    p.add_argument('--exterior',type=float,metavar='Y_HALF_WIDTH')
    p.add_argument('--shape',type=float,nargs=2,metavar=('CURVE','THICK'))
    p.add_argument('--faces',action='store_true')
    p.add_argument('--prefer-expansion',action='store_true')
    p.add_argument('--gc',type=float)
    p.add_argument('--refit',type=int,choices=range(5),default=1)
    p.add_argument('--ceiling',type=float,default=.04)
    p.add_argument('--pairs',type=int,default=96)
    p.add_argument('--seed',type=int,default=63)
    p.add_argument('--scan',action='store_true')
    p.add_argument('--survey',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--only',type=int,nargs='+',choices=range(4))
    a=p.parse_args()
    if a.only and not a.survey:raise ValueError('partial survey only')
    if not (a.second>0. and a.residual>0. and a.t2>0. and a.front[1]>0 and a.front[2]>0):raise ValueError(a)
    Affine.config=(1.,1.,1.,1.,0.,0.)
    Affine.affine=(*a.front,a.adapt,a.t2,a.minA,a.residual,a.second)
    if a.faces and not a.prism:raise ValueError('need --prism')
    if a.shape and (not a.exterior or min(a.shape)<0.):raise ValueError('need --exterior and nonnegative penalties')
    if a.exterior is not None:
        if a.sections or a.prism or (a.t2!=1. and not a.shape) or a.exterior<=0:raise ValueError('invalid exterior combination')
        Affine.affine+=(a.exterior,)
        Affine.experiment.update(
            groups='anchor, fixed front exit or profiled exit, before or after reclocking',
            geometry_domain='fixed first surface, first thickness and gap. Free exit and rear element.',
            calibration='n_fixed n_degree6 normalized_det relative_recovery infinitesimal_error finite_identity W_Fd W_Cd'.split())
        if a.shape:
            Affine.affine+=tuple(a.shape)
            Affine.experiment.update(
                groups='anchor, shape regularized fixed y or shape regularized free y, before or after reclocking',
                calibration='n_fixed n_degree9 normalized_det relative_recovery infinitesimal_error finite_identity W_Fd W_Cd'.split())
    if a.prism:
        if a.sections or a.t2!=1.:raise ValueError('choose a single model')
        if not(0.<a.prism[0]<a.prism[1] and a.prism[2]>=0.):raise ValueError('gap bounds or ridge')
        Affine.affine+=(*a.prism,int(a.faces))
        Affine.experiment.update(
            groups='anchor, fixed gap or affine gap, before or after reclocking',
            geometry_domain='fixed front element, arbitrary d-focal rear lens with bounded positive air gap',
            calibration='n_fixed n_variable normalized_det relative_recovery infinitesimal_error finite_identity W_Fd W_Cd'.split())
    if a.sections:
        if a.t2!=1.:raise ValueError('t2 belongs to the fixed thickness arm')
        Affine.affine+=tuple(a.sections)
        Affine.experiment.update(
            groups='anchor, fixed Petzval or fixed d vertex focus, before or after reclocking',
            calibration='n_P n_V normalized_det relative_recovery infinitesimal_error finite_identity W_Fd W_Cd'.split(),
            section='Finite stationary points with |f c3| < 9, regular d focus coordinates')
    Affine.refit=(a.refit,a.ceiling)
    if a.prefer_expansion:
        Affine.expansion=True
        Affine.experiment.update(sampling='Prioritize A>1, allow other starts on empty stripes. No height restriction on refinement.')
    if a.gc is not None:
        Affine.config+=(a.gc,0.)
        Affine.experiment.update(target_file='runs/d5gc_target.json',directions=['d5_bestApex','r3fit90172'])
    runjob(a,Affine)

