"""Search true shared interface with a nonzero air-gap reserve elsewhere."""
from spacing import *
from reserves import trace
def solve(Z,I,tag,gap,guard,fno):
 set_gap(gap,guard,True,fno)
 cfg=dict(gap=gap,reserve=guard,cement=True,efl=49.5+guard,fno=fno,slot=MODE)
 Z[:,8]=Z[:,7];Z[:,19]=0.
 def judge(z,i,k,mu):
  y=optical(cp.asarray(z),cp.asarray(G[i]),k,False,1.,1.,4)[:,0]
  return cp.sqrt(merit(y,mu)).get()*1000
 print('joint proposals',len(I),cfg)
 scores=[]
 for a in range(0,len(I),512):
  b=a+512
  Z[a:b]=tune(Z[a:b],I[a:b],[(4,.008,33,2),(4,.05,43,2)])
  scores.append(judge(Z[a:b],I[a:b],6,.075))
  if a%2048==0:print(a,np.round(np.nanquantile(scores[-1],[0,.25,.5]),6))
 ix=np.argsort(np.concatenate(scores))[:1184]
 Z=Z[ix];I=I[ix]
 for a in range(0,len(I),448):
  b=a+448;Z[a:b]=tune(Z[a:b],I[a:b],[(6,.15,60,3),(7,1.,60,3)])
 Z[:,8]=Z[:,7];Z[:,19]=0.
 c=judge(Z,I,13,1.)
 ix=np.argsort(c)[:128]
 np.savez('models/'+tag+'.npz',z=Z[ix],I=I[ix],c=c[ix])
 for rank,j in enumerate(ix[:5]):
  x=np.r_[Z[j],cfg['efl']]
  y,a=trace(x,G[I[j]],14,cfg)
  print(tag,rank,c[j],np.linalg.norm(y[:-41])*1000,y[-41:-1].min(),a[17],[names[m] for m in I[j]])
  json.dump(dict(cfg,z=Z[j].tolist(),ids=[names[t] for t in I[j]],proxy_um=c[j],grid=13),open('models/%s_%d.json'%(tag,rank),'w'))
def batch(tag):
 files=['cement','psk','front.npz','apr.npz','tq11.npz','full.npz','recall11.npz','lat11.npz','a1f.npz','a2f.npz','a3f.npz','tpriced.npz','tfixed.npz','at11f.npz','space5.npz','space15.npz']
 Z,I=shortlist(files,5000)
 solve(Z,I,tag,.05,.004,4.079)
if __name__=='__main__':batch(sys.argv[1])
