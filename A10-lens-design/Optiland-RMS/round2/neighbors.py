from solve import *
p=np.load('models/'+sys.argv[1]+'.npz')
j=int(sys.argv[2]) if len(sys.argv)>2 else p['c'].argmin()
f,d,c=G.T
q=np.column_stack((20/d,50*(f-c)/(d-1),1350*(.3*f-d+.7*c)/(d-1)))
x=p['x'][j,25:].reshape(6,3)
print('starting',p['c'][j],j,p['fixed'][j])
for i,t in enumerate(x):
 v=np.linalg.norm(t-q,axis=1)
 print(i,names[p['I'][j,i]],[(names[k],round(v[k],4))for k in np.argsort(v)[:4]])
