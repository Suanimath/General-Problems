"""Full d-line and color response inverse of the two air layers in E4..E6."""
import argparse
from pathlib import Path
import w6axial as driver
G='MISC:Rubin-grey'
GROUPS={
 'normal':{},'grey5':{5:G},'grey6':{6:G},
 'gb':{5:G,6:'SUMITA:K-GFK70'},'gh':{5:G,6:'CDGM:H-ZLAF69'},
 'gs':{5:G,6:'SCHOTT:SF66'},'gf':{5:G,6:'HOYA:FCD515'},
 'gk':{5:G,6:'SUMITA:K-PSFn1'},'ng':{5:'SCHOTT:N-SF66'},
 'sg':{5:'SCHOTT:SF6G05'},'kg':{5:'SUMITA:K-PSFn1'},
 'kb':{5:'SUMITA:K-PSFn2',6:'SUMITA:K-GFK70'},'fcd':{6:'HOYA:FCD515'},
 'sk':{5:'SCHOTT:SF6G05',6:'SUMITA:K-PSFn1'},
 'sz':{5:'SCHOTT:SF6G05',6:'CDGM:H-ZLAF69'},
 'sn':{5:'SCHOTT:SF6G05',6:'HOYA:FCD515'}}
GROUPS.update({k:{4:mat,5:G,6:n6} for k,mat,n6 in [("g1","SCHOTT:SF66","SUMITA:K-GFK68"),("g2","OHARA:BAH28","SUMITA:K-GFK68"),("g3","OHARA:BAH28","CDGM:H-ZLAF69"),("g4","SUMITA:K-PFK90","SUMITA:K-GFK68"),("g5","SUMITA:K-PFK90","SCHOTT:SF66"),("g6","OHARA:S-NSL2","SCHOTT:SF66"),("g7","SUMITA:K-GFK68","SCHOTT:SF66"),("g8","MISC:Rubin-lowiron","SUMITA:K-GFK68")]})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--source',default='KWp3')
    p.add_argument('--groups',nargs='+',default=list(GROUPS),choices=list(GROUPS))
    p.add_argument('--samples',type=int,default=16384)
    p.add_argument('--keep',type=int,default=1)
    p.add_argument('--seed',type=int,default=366)
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if a.samples<112 or a.samples%2 or not 1<=a.keep<=16:raise ValueError()
    driver.GROUPS=GROUPS
    driver.NAMES='paraxial finite rms_mm cap edge distortion min_color_bulk petzval_error scaled_abcd_error shape_step q8_shift range ttl root axial_FC_drift spectral_score roots sample'.split()
    orig=Path('w6axial.cuh').read_text()
    code=orig[:orig.index('DEV void tripleA')]+Path('w6bilin.cuh').read_text()+'\n'+orig[orig.index('KERNEL void verifyA'):]
    driver.main(a,code,dict(geometry='fixed E1..3, E7..8. Two coupled air layers E4..6. Full d ABCD, track, initial Petzval, E6 rear power.',
                      inverses=['P d-line Petzval','C axial F-C correction']))
