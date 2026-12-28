from mixed import *
rng=np.random.default_rng(93777)
def build(B):
 base=[load(t) for t in ['best','E9','d29','L11','m308','endproj320','s06']]
 Z=[];I=[]
 while len(Z)<B:
  j=len(Z)
  a,i=base[j%len(base) if j%2 else 0]
  i=i.copy();z=a.copy()
  if j>=len(base):
   u=rng.choice([.25,.6,1.,1.5])
   z[:12]+=np.repeat(rng.normal(size=6)*.8*u,2)
   for l in (1,3,5,7,9):
    if a[l+12]<.25:z[l:l+2]+=rng.normal()*1.95*u;z[l+1]=z[l]+.03*rng.normal()
   z[12:23]*=np.exp(rng.normal(size=11)*u*.21)
   z[23]=rng.uniform(.08,9.92)
   for _ in range(rng.integers(4)):
    l=rng.integers(6);i[l]=near[i[l],rng.integers(1,110)]
  if loss(z,G[i],0)<3300:Z.append(z);I.append(i)
 return np.stack(Z),np.stack(I)
def record(z,I,c,label):
 np.savez('models/'+label+'.npz',z=z,I=I,c=c)
 idx=c.argsort()[:40]
 v=[(loss(z[j],G[I[j]],3),j) for j in idx]
 for w,j in sorted(v)[:4]:
  print(label,j,round(c[j],6),round(w,6),[names[i]for i in I[j]])
  save('models/'+label+str(j),z[j],I[j],3)
if __name__=='__main__':
 tag=sys.argv[1];B=int(sys.argv[2])
 print(cp.cuda.runtime.getDeviceProperties(0)['name'],G.shape,len(ok))
 z,I=build(B)
 print('init',z.shape)
 z,I=mixed(z,I,[(5,.004,.001,0,115),(4,.024,.003,0,85),(6,.09,.004,0,90),(6,.08,.003,.00014,65),(4,.06,.003,.00045,70),(4,.08,.004,.0018,70),(4,.15,.005,.009,50)],'models/'+tag+'c')
 z,c=optimize(z,I,[(4,.03,85),(6,.19,58),(6,.95,40)])
 record(z,I,c,tag)
