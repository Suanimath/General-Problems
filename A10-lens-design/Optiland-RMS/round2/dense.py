"""Polish on a denser independent pupil grid. Preserve margins on high density recheck."""
from fine import *
def run(src,dst):
 z,I=load(src);g=G[I];m=json.load(open(src+'.json'))
 x=np.r_[z,m.get('efl',49.501)]
 for k,n in [(8,110),(14,85)]:
  trial=polish(x,g,k,n)
  v,r,_=measure(trial,g)
  print('dense',k,v,r)
  if r>-2.e-7:x=trial
 print('final',measure(x,g)[:2])
 save_sq(dst,x,I)
if __name__=='__main__':run(*sys.argv[1:])
