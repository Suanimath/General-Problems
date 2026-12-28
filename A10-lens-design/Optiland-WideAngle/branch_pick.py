"""Restore selected geometry proposals from a catalog archive for full MTF refinement."""
from model import *
def pick(label,indices):
 assert label.startswith('branch_')
 data=np.load('models/'+label+'.npz')
 for j in indices:
  z=data['z'][j];i=data['I'][j];m=data['meta'][j]
  print(label,j,m,[names[k]for k in i])
  save(label+'_pick'+str(j),z,i,int(data['slot']),float(data['efl']),float(data['fno']),metadata=m.tolist())
if __name__=='__main__':
 for spec in sys.argv[1:]:
  a,*r=spec.split(',');pick(a,list(map(int,r)))
