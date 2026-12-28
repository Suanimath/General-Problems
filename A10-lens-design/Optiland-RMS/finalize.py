from solve import *
pool=np.load(sys.argv[1]+'.npz')
best=np.inf
for j in range(8):
 z=pool['z'][j];i=pool['I'][j];g=G[i]
 for n in range(2):
  v=loss(z,g,3)
  if v<best:
   best=v;save('best',z,i,3)
   print(j,n,best,flush=True)
  if n==0:z=fit(z,g,3,85)
