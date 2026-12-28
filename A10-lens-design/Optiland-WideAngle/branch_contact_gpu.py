"""Constrained common-cap GPU reoptimization. No changes to the shared CUDA files."""
from pathlib import Path
import band,sqp,gpu,search,branch_gpu
from model import *

def adapt(index):
 k=2*index+1
 class LocalCode:
  def __init__(self,fn):self.fn=fn
  def read_text(self):
   text=Path(self.fn).read_text();marker=' for(int i=0;i<16;i++){\n  double d=s[16+i];ttl+=d;'
   assert marker in text
   text=text.replace(marker,f' double rgroup=fmax(r[{k}],r[{k+1}]);\n for(int l={k-1};l<={k+2};l++)r[l]=rgroup;\n'+marker)
   return text.replace(' double frac=s[57];',f' y[{3*k}]=y[{3*k+1}]=0.;\n double frac=s[57];')
 original=band.Path;band.Path=LocalCode
 try:gpu.mod=band.compile_kernel()
 finally:band.Path=original
 base=band.combined
 def common(z,g,order,jac=False,mu=1.,beta=1.,it=3):
  assert z.shape[1]==33
  x=z.copy();x[:,k+1]=x[:,k];x[:,16+k]=0.
  y=base(x,g,order,jac,mu,beta,it)
  if jac:
   y[:,1+k]+=y[:,2+k];y[:,2+k]=0.;y[:,17+k]=0.
  return y
 gpu.optical=sqp.optical=search.optical=common
 def tune(z,i,stages,verbose=False):
  y=sqp.tune(z,i,stages,verbose)
  y[:,k+1]=y[:,k];y[:,16+k]=0.
  return y
 branch_gpu.tune=tune
if __name__=='__main__':
 source,dst=sys.argv[1:3];pos=int(np.load('models/'+source+'.npz')['contact'])
 adapt(pos)
 branch_gpu.run(source,dst,0,int(sys.argv[3]),'branch_c1')
 for file in Path('models').glob(dst+'_*.json'):
  cfg=json.loads(file.read_text());cfg['contact_after_element']=pos+1
  file.write_text(json.dumps(cfg,indent=2))
