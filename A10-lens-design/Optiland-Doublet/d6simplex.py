"""Energy fractions in two thick glasses and air, A specified before material selection.
Run with o6submit.sh. Both initial stop placements obey the axial domain.
"""
import argparse
from d6axial import Axial,lib
from d6split import Split
from d6height import runjob
class Simplex(Axial):
    experiment=dict(Axial.experiment,
        groups='anchor, fixed air fraction vs mixed-response extremum, matrix or finite',
        fields='finite matrix AC_energy_error KLU_error focus_F_minus_C root roots crown_first rays initial_A'.split(),
        geometry_domain='both h1 charts, A fixed on generation only, h1,h2>0.02, t2>=2 and <1e6, gap>=1e-6')
    @classmethod
    def get_function(cls,key):
        if key.endswith('DH') or key=='atlas_finish':
            return lib(simplex=cls.geometry).get_function(key)
        return Split.get_function(key)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--geometry',nargs=5,metavar=('A','Ef','t1','alpha','beta'),type=float,
                   default=[1.18,.16,32.,.07,.75])
    p.add_argument('--pairs',type=int,default=64)
    p.add_argument('--seed',type=int,default=18)
    p.add_argument('--scan',action='store_true')
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    A,ef,t,alpha,beta=a.geometry
    if not(.25<=A<10 and 0.<ef<20. and 2.<=t<1.e5 and 0.<alpha<1. and 0.<beta<1.):raise ValueError(a)
    Simplex.geometry=tuple(a.geometry)
    runjob(a,Simplex)
