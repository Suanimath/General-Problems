"""Direct two-parameter inverse on the exact d focal locus. CUDA GPUQ."""
import argparse
from d6axial import Axial,lib
from d6split import Split
from d6height import runjob,COUNTS
class Focal(Axial):
    experiment=dict(Axial.experiment,
        groups='anchor, original x/t or stratified x/t, before or after corrective steps',
        fields='after before d_power_error focal_row_error focus_F_minus_C root branches crown_first rays height_A'.split(),
        calibration='n_original n_box abs_constant_DEN relative_recovery infinitesimal_error finite_identity W_Fd W_Cd'.split(),
        counts=[('expanded_transmitted' if s=='second_root' else s) for s in COUNTS],
        geometry_domain='two free variables X=f*c and T=t1/f, >1um/1000 air spacing, physical positive bfl',
        ranking_note='Fixed and perturbed first elements. Same G-C row targets. No independent focus per wavelength.')
    @classmethod
    def get_function(cls,key):
        if key.endswith('DH') or key=='atlas_finish':
            return lib(rows=cls.config,refit=cls.refit,focal=cls.focal).get_function(key)
        return Split.get_function(key)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--scale',nargs=2,metavar=('X','T'),type=float,default=[1.,1.])
    p.add_argument('--colour',nargs=2,metavar=('A','B'),type=float,default=[1.,1.])
    p.add_argument('--window',nargs=4,metavar=('XL','XH','TL','TH'),type=float,default=[-.8,1.1,.12,2.1])
    p.add_argument('--gc',type=float)
    p.add_argument('--gap',type=float,nargs=2,metavar=('LOW','HIGH'),help='solve X or T from an air spacing in this multiple of the reference gap')
    p.add_argument('--refit',type=int,choices=range(5),default=1)
    p.add_argument('--ceiling',type=float,default=3.)
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--seed',type=int,default=22)
    p.add_argument('--scan',action='store_true')
    p.add_argument('--check',action='store_true')
    p.add_argument('--survey',action='store_true',help='Record all four censuses only, even if one has no transmitted ray.')
    p.add_argument('--only',type=int,nargs='+',choices=range(4))
    a=p.parse_args()
    if a.only and not a.survey:raise ValueError('subset must be a census')
    if a.window[2]<=0 or a.window[3]<a.window[2] or a.window[1]<a.window[0]:raise ValueError('window')
    Focal.config=tuple(a.scale+a.colour+[0.,0.])
    if a.gap is not None:
        if not 0<a.gap[0]<=a.gap[1]:raise ValueError('gap ratios')
        Focal.experiment.update(groups='anchor, fixed gap at reference c1 or fixed gap at reference t1, raw or corrected')
    Focal.focal=tuple(a.window+[a.seed]+(a.gap or [0.,0.]))
    Focal.refit=(a.refit,a.ceiling)
    if a.gc is not None:
        Focal.config+=(a.gc,0.)
        Focal.experiment.update(target_file='runs/d5gc_target.json',directions=['d5_bestApex','r3fit90172'])
    runjob(a,Focal)
