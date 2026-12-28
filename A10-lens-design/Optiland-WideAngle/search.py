from sqp import *
import gpu
def rank(z,I,k=4,mu=.95,it=5):
 y=optical(cp.asarray(z),cp.asarray(G[I]),k,False,1.,1.,it)[:,0]
 return 1000*cp.sqrt(merit(y,mu)).get()
def stats(z,i,c,tag):
 ix=np.argsort(c)[:256]
 np.savez('models/'+tag+'.npz',z=z[ix],I=i[ix],c=c[ix],slot=MODE,efl=gpu.efl,fno=gpu.fnum)
 for j,k in enumerate(ix[:4]):
  save(tag+'_'+str(j),z[k],i[k],MODE,gpu.efl,gpu.fnum,proxy=c[k])
  print(tag,j,c[k],[names[a]for a in i[k]])
def stage(Z,I,tag,stages,nkeep=448):
 print('input',tag,len(Z),'slot',MODE,'efl',gpu.efl,'fno',gpu.fnum)
 todo=[]
 for a in range(0,len(Z),448):
  b=a+448;z=Z[a:b];i=I[a:b]
  c=rank(z,i,0,.001,3)
  j=np.where(c<2.e3)[0]
  print('feasible',len(j),'/',len(z),np.min(c))
  if not len(j):continue
  z=tune(z[j].copy(),i[j],stages,True)
  c=rank(z,i[j],2,.075,4)
  todo.append((z,i[j],c))
 if not todo:raise ValueError('no feasible start')
 z,i,c=map(np.concatenate,zip(*todo));ix=np.argsort(c)[:nkeep]
 z=tune(z[ix],i[ix],[(2,.1,68,3),(3,.86,63,4)],True)
 i=i[ix]
 c=rank(z,i)
 stats(z,i,c,tag)
if __name__=='__main__':
 rng=np.random.default_rng(int(sys.argv[3]))
 Z,I=initial(rng,int(sys.argv[2]))
 stage(Z,I,sys.argv[1],[(0,.003,64,3),(1,.016,86,3),(1,.048,67,3)])
