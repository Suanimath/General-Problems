"""Constrain the total track as a secondary engineering metric only."""
from finish import *
def run(files,eps=.01):
 records=[];best={}
 for src in files:
  z,i,s=load(src);ttl=sum(measure(z,i,s)[2][4:8]);print(src,'TTL',ttl)
  for target in [250.,225.,200.,180.,160.,150.,140.,130.,120.,110.,105.,100.]:
   while ttl>target+8.:
    x=refine(z,i,s,2,eps,55,track=ttl-7.)
    v,r,a=measure(x,i,s,3,eps);new=sum(a[4:8])
    if r>1.e-5 or new>ttl-5.:break
    z=x;ttl=new
   if ttl>target:
    x=refine(z,i,s,2,eps,110,track=target-.002)
    v,r,a=measure(x,i,s,3,eps)
    if r>1.e-5 or sum(a[4:8])>target+.001:break
    z=x;ttl=sum(a[4:8])
   else:
    x=refine(z,i,s,2,eps,60,track=target-.002)
    v,r,a=measure(x,i,s,3,eps)
    if r<1.e-5 and sum(a[4:8])<target+.001:z=x;ttl=sum(a[4:8])
   v,r,a=measure(z,i,s,3,eps)
   records.append((src,target,z,i,s,ttl,v,r))
   if r<=1.e-5 and (target not in best or v<best[target][0]):best[target]=(v,z,i,s,src)
 for target,(u,z,i,s,src) in best.items():
  z=refine(z,i,s,3,eps,35,track=target-.002);u,v,a=measure(z,i,s,4,eps)
  print('track',target,src,'RMS',u,'max viol',v,'t',sum(a[4:8]))
  save('track%d'%target,z,i,s,eps=eps)
 a,b,c,d,e,f,g,h=map(np.array,zip(*records));np.savez('models/profile.npz',src=a,target=b,z=c,i=d,s=e,ttl=f,c=g,v=h)
if __name__=='__main__':run(sys.argv[1:])
