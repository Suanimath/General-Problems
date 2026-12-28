from pathfit import *
for i in [0,1,6,22,10,9,2,4,28,5,12,19]:
 z,I=load('p%02d'%i)
 z,I=path(z,I,steps=135)
 z=fit(z,G[I],2,90)
 print(i,loss(z,G[I],3),flush=True);save('s%02d'%i,z,I,3)
