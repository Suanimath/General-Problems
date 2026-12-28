"""Execute small independent stop-location comparisons in a shared GPU slot."""
from model import *
import branch_gpu as fit,band,search,gpu,sqp,evolve,screen,cupy as cp,gc,resource

def run(spec):
 src,out,ref,count=spec.split(',')
 assert src.startswith('branch_') and out.startswith('branch_') and ref.startswith('branch_')
 data=np.load('models/'+src+'.npz')
 slot=int(data['slot'])
 assert json.loads(Path('models/'+ref+'.json').read_text())['slot']==slot
 assert abs(float(data['efl'])-efl)<1.e-9 and abs(float(data['fno'])-fnum)<1.e-9
 for module in (fit,band,search,gpu,sqp,evolve,screen):module.MODE=slot
 print('source',src,'slot',slot,'reference',ref,'count',count,flush=True)
 fit.run(src,out,0,min(int(count),len(data['z'])),ref)
 cp.cuda.runtime.deviceSynchronize()
 gc.collect();cp.get_default_memory_pool().free_all_blocks();cp.get_default_pinned_memory_pool().free_all_blocks()
 print('rss MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.,flush=True)
if __name__=='__main__':
 for spec in sys.argv[1:]:run(spec)
