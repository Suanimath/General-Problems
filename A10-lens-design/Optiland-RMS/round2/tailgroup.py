"""Fix an anomalous-dispersion front pair, then solve the rear quartet conditionally."""
from bridge import *
from joined import solve as cement_search
def quarter(src,tag,mode):
 z,i=load('models/'+src)
 if mode=='bond':
  Z,I=shortlist([src,'altbasin.npz','altpairs.npz','bridge.npz','cold.npz','rear.npz'],2050)
  cement_search(Z,I,tag,.05,.002,4.0796)
  return
 os.environ['FRONT_LOCK']='2'
 sets=[];known=set()
 for step in range(6):
  lam=[8e-7,2.e-6,5.e-6,12e-6,1.5e-6,1e-5][step]
  prof=(lam,[.004,.05,.11][step%3],[.002,.008,.015][step%3],1.5*lam)
  X,J,v=sample_path(z,i,2026153+step,5200,prof)
  assert (J[:,:2]==i[:2]).all()
  count=0
  for k in np.argsort(v):
   if tuple(J[k]) in known:continue
   known.add(tuple(J[k]))
   if count%3!=0: X[k]=transport(z,G[i],G[J[k]])
   sets.append((X[k],J[k]));count+=1
   if count>=860:break
  print('rear',step,count,'min',np.nanmin(v))
 Z,I=map(np.stack,zip(*sets))
 solve_designs(Z,I,tag,1152)
if __name__=='__main__':quarter(*sys.argv[1:])
