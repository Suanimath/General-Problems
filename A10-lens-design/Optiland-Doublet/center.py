"""Secondary challenge-independent targets. Use exact nominal EFL and F-C coincidence."""
from finish import *
def pool():
 rows=[];seen=set()
 for file in ('nominal','anchor1','anchor6','anchor46','anchor7','anchor0'):
  z,i,s=load(file);rows.append((z,i,s));seen.add((s,*i))
 for label,n in [('suite',45),('branchB',28),('branchA',8),('first',9)]:
  t=np.load('models/'+label+'.npz')
  for z,i,s in zip(t['z'][:n],t['i'][:n],t['s'][:n]):
   if (s,*i)not in seen:rows.append((z,i,s));seen.add((s,*i))
 return rows
def run():
 data=pool();records=[]
 print('candidates',len(data))
 for a,(z,i,s) in enumerate(data):
  x=refine(z,i,s,2,.02,nit=85,fixed_f=100.,focus=True)
  u,v,state=measure(x,i,s,3,.02)
  if abs(state[10])>1.e-6 or v>1.e-5:continue
  if not records or u<min(r[0]for r in records):print('progress',a,u,*[names[m]for m in i],s,'FC',state[10])
  records.append((u,x,i,s))
 records.sort(key=lambda r:r[0]);c,z,i,s=map(np.stack,zip(*records));np.savez('models/primary.npz',z=z,i=i,s=s,c=c)
 for k,(u,x,h,t)in enumerate(records[:4]):
  for a in [3,4]:x=refine(x,h,t,a,.02,nit=40,fixed_f=100.,focus=True)
  u,v,state=measure(x,h,t,5,.02)
  print('rank',k,u,v,*[names[m]for m in h],t,state)
  save('primary_%d'%k,x,h,t,k=5,eps=.02)
if __name__=='__main__':run()
