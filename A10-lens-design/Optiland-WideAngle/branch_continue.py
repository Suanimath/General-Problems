"""Grow field and object cone in a retreat from the paraxial limit."""
from evolve import *
import band,gpu,screen,resource
screen.absorb.update(json.loads(Path('runs/bulk_power.json').read_text())['known'])
from functools import lru_cache
@lru_cache(None)
def kernel(step):
 if step==10:return original
 class LocalCode:
  def __init__(self,path):self.path=path
  def read_text(self):
   s=Path(self.path).read_text()
   assert '(field*10)' in s and '(f*10)' in s
   return s.replace('(field*10)',f'(field*{step})').replace('(f*10)',f'(f*{step})')
 old=band.Path;band.Path=LocalCode
 try:return band.compile_kernel()
 finally:band.Path=old
original=gpu.mod
def setup(step,F):
 gpu.mod=kernel(step);gpu.fnum=F
def solve(source,dst,start,stop,method):
 assert dst.startswith('branch_')
 q=np.load('models/'+source+'.npz');slot=int(q['slot']);assert slot==MODE
 Z=q['z'][start:stop];I=q['I'][start:stop];F=float(q['fno'])
 print('slot',slot,'size',len(Z),'method',method,cp.cuda.runtime.getDeviceProperties(0)['name'])
 rows=[]
 for pos in range(0,len(Z),254):
  z=Z[pos:pos+254].copy();i=I[pos:pos+254].copy()
  j=np.arange(len(i))+pos+start
  for step,f,stage in ([(6,5.6,[(0,.005,47,3)]),(8,4.3,[(1,.022,52,3)]),(10,F,[(1,.025,48,3),(1,.085,42,3)])]
                        if method else [(10,F,[(0,.005,47,3),(1,.022,52,3),(1,.025,48,3),(1,.085,42,3)])]):
   setup(step,f)
   u=search.rank(z,i,0,.002,3)
   ok=np.flatnonzero(u<1.e3)
   j=j[ok];z=z[ok];i=i[ok]
   if not len(i):break
   z=tune(z,i,stage)
  if not len(i):continue
  errs=search.rank(z,i,2,.075,4)
  print('batch',pos,'retained',len(i),'percentiles',np.round(np.quantile(errs,[0,.2,.5]),6))
  rows.append((z,i,j,errs))
 setup(10,F)
 if not rows:return
 z,i,j,errs=map(np.concatenate,zip(*rows))
 use=np.argsort(errs)[:200];z=z[use];i=i[use];j=j[use]
 z=tune(z,i,[(2,.1,74,4),(3,.87,69,4)],True)
 c=search.rank(z,i,4,1.,5);good=np.flatnonzero(np.isfinite(c)&(c<4.5))
 result=np.full(len(i),np.inf)
 for p in range(0,len(good),8):
  ix=good[p:p+8]
  result[ix]=screen.measure(z[ix],i[ix],slot,efl,F,128)[0]
 sort=np.argsort(result)
 np.savez('models/'+dst+'.npz',z=z[sort],I=i[sort],slot=slot,efl=efl,fno=F,origin=j[sort],proxy=c[sort],screen=result[sort])
 for t,k in enumerate(sort[:8]):
  if not np.isfinite(result[k]):continue
  print(t,'origin',j[k],c[k],result[k])
  save(dst+'_'+str(t),z[k],i[k],slot,efl,F,proxy=c[k],screen=result[k])
 print('qualified',len(good),'peak rss MiB',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
if __name__=='__main__':solve(sys.argv[1],sys.argv[2],*map(int,sys.argv[3:]))
