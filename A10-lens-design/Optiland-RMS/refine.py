from mixed import *
p=np.load('continuous.npz')
x=p['x'][np.argsort(p['c'])[:288]]
z,I=mixed(x,None,[(5,.012,.002,0,130),(4,.04,.003,0,100),(4,.05,.002,.00012,80),(4,.08,.002,.00055,80),(4,.12,.003,.002,75),(4,.2,.004,.01,65)],'dense')
z,c=optimize(z,I,[(5,.035,90),(4,.15,80),(2,.85,55)])
np.savez('densecat.npz',z=z,I=I,c=c)
for j in np.argsort(c)[:10]:
 print(j,c[j],loss(z[j],G[I[j]],3),flush=True)
 save('d'+str(j),z[j],I[j],3)
