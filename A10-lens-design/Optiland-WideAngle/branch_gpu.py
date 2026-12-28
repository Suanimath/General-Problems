"""Same-budget guarded CUDA search with exact 128 pupil scoring on the finalists."""
from evolve import *
import screen,resource
screen.absorb.update(json.loads(Path('runs/bulk_power.json').read_text())['known'])
def run(source,tag,left,right,ref='edgemix2'):
 assert tag.startswith('branch_')
 p=np.load('models/'+source+'.npz');Z=p['z'][left:right];I=p['I'][left:right]
 m=p.get('meta',np.zeros((right,1)))[left:right]
 base,bi=load(ref);i0=len(Z)
 Z=np.vstack([Z,base]);I=np.vstack([I,bi]);m=np.vstack([m,np.full((1,m.shape[1]),-1)])
 print(cp.cuda.runtime.getDeviceProperties(0)['name'],Z.dtype,'start',len(Z),'mode',MODE,'ref',ref)
 out=[]
 for a in range(0,len(Z),256):
  z=Z[a:a+256];i=I[a:a+256]
  c=search.rank(z,i,0,.002,3)
  j=np.flatnonzero(c<1.e3)
  if len(j)==0:continue
  z=tune(z[j].copy(),i[j],[(0,.004,34,3),(1,.018,47,3),(1,.075,39,3)])
  loss=search.rank(z,i[j],2,.085,4)
  print('batch',a,len(j),np.round(np.nanquantile(loss,[0,.2,.5]),5))
  out.append((z,i[j],loss,a+j))
 z,i,u,ix=map(np.concatenate,zip(*out))
 use=[];seen=set()
 for j in np.argsort(u):
  key=tuple(i[j])+tuple(np.sign(z[j,:16]))
  if key not in seen or len(use)<48:use.append(j);seen.add(key)
  if len(use)==184:break
 control=np.nonzero(ix==i0)[0]
 if len(control) and int(control[0]) not in use:use.append(int(control[0]))
 use=np.asarray(use);ix=ix[use];i=i[use];u=u[use];z=z[use]
 z=tune(z,i,[(2,.14,64,4),(3,.95,65,4)],True)
 geo=search.rank(z,i,4,1.,5)
 valid=np.isfinite(geo)&(geo<3.28)
 scores=np.full(len(z),np.inf);v=np.flatnonzero(valid)
 for j in range(0,len(v),8):
  idx=v[j:j+8];scores[idx]=screen.measure(z[idx],i[idx],MODE,efl,fnum,128)[0]
 order=np.argsort(scores+np.maximum(0.,geo-3.02)*.03)
 np.savez('models/'+tag+'.npz',z=z[order],I=i[order],proxy=geo[order],screen=scores[order],origin=ix[order]+left,meta=m[ix[order]],slot=MODE,efl=efl,fno=fnum)
 j=np.flatnonzero(ix==i0)
 print('proxy/pupil control',geo[j],scores[j])
 for j,k in enumerate(order[:8]):
  if not np.isfinite(scores[k]):continue
  save(tag+'_'+str(j),z[k],i[k],MODE,efl,fnum,proxy=geo[k],screen=scores[k])
  print(j,geo[k],scores[k],int(m[ix[k],0]),ix[k]+left,[names[g]for g in i[k]])
 print('valid',len(v),'rss_MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)
if __name__=='__main__':run(sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),*sys.argv[5:])
