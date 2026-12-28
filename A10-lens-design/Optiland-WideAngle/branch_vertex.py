"""A stop is an annulus.  Its clear axial center contains no holder.

Use an independent positive numerical air propagation buffer at the
center while retaining 20 um for the actual knife edge.  The full
conical support receives a separate, extended-radius certificate.
"""
from branch_refine import *
from shadow import labels
import branch_refine as refine, branch_cone as bc

class Annular(Task):
 def evaluate(self,x,n,m):
  r,g,M=super().evaluate(x,n,m)
  assert self.slot in (3,4) and not self.full_stop and labels(self)[-3]=='stop_axis_out'
  g.v[-3]+=self.stop_clearance-float(os.getenv('BRANCH_APEX','.0006'))
  return r,g,M
def main(key,out):
 assert key.startswith('branch_') and out.startswith('branch_')
 assert os.getenv('BRANCH_CONE')=='1'
 refine.Task=Annular
 try:trial(key,out,None,0,False)
 finally:refine.Task=Task
 q=bc.certificate(out)
 assert q['previous_lower_bound']>.01999 and q['next_lower_bound']>.15
if __name__=='__main__':
 for pair in sys.argv[1:]:main(*pair.split(','))
