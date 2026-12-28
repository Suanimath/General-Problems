from first import *
q=np.load('models/'+sys.argv[1]+'.npz');sl=slice(int(sys.argv[3]),int(sys.argv[4]))
z,i,s=(q[key][sl]for key in ['z','i','s'])
search(z,i,s,sys.argv[2],n=3072)
