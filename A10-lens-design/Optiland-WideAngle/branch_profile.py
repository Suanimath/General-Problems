"""Use index and attenuation curvature with either placement of the pupil rim."""
import curvature
from branch_vertex import Annular
from branch_refine import *
def setup(key):
 assert key.startswith('branch_')
 cfg=json.loads(Path('runs/'+key+'_envelope.json').read_text())
 gap,margin,tip,limit,E,F=cfg['reserve']
 z,i=load(key);slot=json.loads(Path('models/'+key+'.json').read_text())['slot']
 assert slot in (3,4)
 nom=np.r_[z,E,F]
 kind=Annular if 'apex'in cfg else Task
 job=kind(i,slot,gap=gap,margin=margin)
 job.stop_clearance=tip;job.dlimit=limit;job.full_stop=False
 job.cap_limit=cfg.get('cap_limit',.995)
 job.blank_buffer=cfg.get('blank_buffer',(1.00135,.00015))
 job.extras=tuple(sorted(set(np.arange(.125,30.01,.125))-set(job.fields)))
 job.hold_nominal=True
 t=transfer(z,G[i],np.full((8,3),1.65))
 x=np.r_[t,E,F,coords[i].ravel(),curvature.alpha[i].ravel()]
 return job,nom,x
if __name__=='__main__':
 os.environ['WIDE_DISCRETE']='0';os.environ['BRANCH_APEX']='.0006'
 curvature.setup=setup
 os.environ['JET_N']=os.getenv('BRANCH_N','8')
 os.environ['JET_M']=os.getenv('BRANCH_M','10')
 for key in sys.argv[1:]:curvature.profile(key)
