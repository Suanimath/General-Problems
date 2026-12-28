from finish import *
z,i,s=load('quick_0')
z[8]=1.
for k in [3,4,5]:
 z=refine(z,i,s,k,0.,nit=25,verbose=True);z[8]=1.
 u,c,a=measure(z,i,s,k,0.)
 print(k,u,c,(u/20)**2,a)
z[8]=1.-1.e-10
save('nominal',z,i,s,k=5,eps=0.)
