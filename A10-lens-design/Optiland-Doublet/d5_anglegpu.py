"""Physical incidence and exact focus search inside a GPUQ lease."""
from d5_anglesearch import run,validate,host,Path,sys
from d5_atlasrun import equal
def work(tag='d5_angleG',keys='d5_bestApex,mix2',sample='0',cap='176',quota='96',modes='fixed,r2,normal,cubic,chief,kick,pupil,marginal'):
    assert not host and not Path('models/'+tag+'.npz').exists()
    validate(tag+'Test','16000')
    run(tag,keys,sample,cap,'68413',modes,'10','1','1')
    equal(tag,tag+'Equal',int(quota))
if __name__=='__main__':work(*sys.argv[1:])
