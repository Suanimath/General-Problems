from finish import *
z,i,s=fixture()
idx=['SUMITA:K-FIR98UV','SCHOTT:LITHOTEC-CAF2','SCHOTT:N-BK7','OHARA:S-FPL53','SCHOTT:N-LAK22','SCHOTT:N-LAK33A','SCHOTT:SF2','SCHOTT:N-SF10','SCHOTT:N-BAK1','SUMITA:K-GFK68','SUMITA:K-GFK70','CDGM:H-LAF54','OHARA:S-TIH6','SCHOTT:N-FK51A','HOYA:FCD705','SCHOTT:N-F2','SCHOTT:N-LASF31A','LZOS:Bassarab','SUMITA:K-PSFn215','SCHOTT:N-KZFS4','SCHOTT:N-KZFS11']
pool=[names.index(a) for a in idx if a in names]
rows=[];best=np.inf
for j in pool:
 for k in pool:
  if V[j]-V[k]<14:continue
  p=V[j]/(V[j]-V[k]);c1=.45*p/(N[j]-1);c2=c1-p/(N[j]-1)
  x=np.array([c1,c2,c2,.35,.02,.21,.0,.5,.0]);i=np.array([j,k]);s=0
  m=refine(x,i,s,1,.001,nit=40)
  u,viol,a=measure(m,i,s,2,.001)
  if viol>1.e-5:continue
  rows.append((u,m,i,s))
  if u<best:
   best=u;print(best,names[j],names[k],'slot',s,'x',np.round(m,6))
rows.sort(key=lambda x:x[0]);u,z,i,s=map(np.stack,zip(*rows));np.savez('models/manual.npz',z=z,i=i,s=s,c=u)
