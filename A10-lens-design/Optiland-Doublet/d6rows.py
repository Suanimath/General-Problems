"""Dual reverse row charts. GPU DP only. Run via ../o6submit.sh."""
import argparse
from d6axial import Axial,lib
from d6split import Split
from d6height import runjob,COUNTS
class Rows(Axial):
    experiment=dict(Axial.experiment,
        groups='anchor, fixed first curvature vs fixed first thickness, matrix or finite',
        fields='finite matrix d_power_error sensor_row_error focus_F_minus_C root roots crown_first rays polynomial_fit_relative'.split(),
        calibration='n_fixed_curvature n_fixed_thickness polynomial_fit_max relative_recovery infinitesimal_error finite_identity W_Fd W_Cd'.split(),
        counts=[('multiple_positive' if s=='two_solutions' else s) for s in COUNTS],
        geometry_domain='T1/f in [2/f,MAXT] or c1*f in [-MAXX,MAXX], gap>1e-6, positive sensor distance',
        ranking_note='Both spectral rows originally matched, matrix distance breaks near ties. Numerical roots only.')
    @classmethod
    def get_function(cls,key):
        if key.endswith('DH') or key=='atlas_finish':
            return lib(rows=cls.config,refit=cls.refit).get_function(key)
        return Split.get_function(key)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--scale',nargs=2,metavar=('X','T'),type=float,default=[1.,1.])
    p.add_argument('--colour',nargs=2,metavar=('A','B'),type=float,default=[1.,1.])
    p.add_argument('--box',nargs=2,metavar=('T1','c1'),type=float,default=[5.,4.])
    p.add_argument('--gc',type=float,help='Fraction of archived G-C row correction. The BPH target is from r3fit90172.')
    p.add_argument('--refit',type=int,choices=range(5),help='Two-ring 4-angle rule and preview corrections per candidate.')
    p.add_argument('--ceiling',type=float,default=2.,help='Use uncorrected estimate above this starting loss.')
    p.add_argument('--focus',action='store_true',help='Also shift the common paraxial sensor target by the projected focus correction')
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--seed',type=int,default=18)
    p.add_argument('--scan',action='store_true')
    p.add_argument('--survey',action='store_true')
    p.add_argument('--only',type=int,nargs='+',choices=range(4))
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    if a.only and not a.survey:raise ValueError('subset must be a census')
    Rows.config=tuple(a.scale+a.colour+a.box)
    Rows.refit=None if a.refit is None else (a.refit,a.ceiling)
    if Rows.refit is not None:
        Rows.experiment.update(groups='anchor, fixed first curvature vs fixed thickness, raw vs nonlinear ranking',
           fields='after before d_power_error sensor_row_error focus_F_minus_C root roots crown_first rays polynomial_fit_relative'.split(),
           ranking_note='2 x 4 pupil. Same shared corrections. Only ranking uses provisional corrected values. Geometric long runs begin at raw root.')
    if a.gc is not None:
        Rows.config+=(a.gc,1. if a.focus else 0.)
        Rows.experiment.update(target_file='runs/d5gc_target.json',directions=['d5_bestApex','r3fit90172'])
    runjob(a,Rows)

