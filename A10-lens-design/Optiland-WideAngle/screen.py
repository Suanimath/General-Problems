"""CUDA FP64 direct complex-pupil correlation. No geometric blur approximation."""
from model import *
import cupy as cp
from duty import pace
src=Path("wide.cu").read_text().split('extern "C"')[0]+Path('screen.cu').read_text()
mod=cp.RawModule(code=src,options=('--std=c++17',))
absorb=json.loads(Path('runs/attenuation.json').read_text())

def bundle(z,i,slot,E,F):
 a=physical(z,i,slot,E,F);X=0.;U=1.;n=1.
 for j in range(16):
  h=G[i[j//2],1] if j%2==0 else 1.
  if (slot>=8 and j>=slot-8) or (slot<8 and j>=2*slot):
   U-=a[j]*(h-n)*X;X+=a[16+j]*U/h
  if slot<8 and j==2*slot-1:X+=a[16+j]*(1.-a[33])
  n=h
 return np.r_[a[:32],G[i].ravel(),a[32:]],-X/U,[absorb[names[k]] for k in i]

def measure(z,i,slot,E,F,N,fields=(0.,10.,20.,30.)):
 S,X,T=map(lambda a:cp.asarray(np.stack(a),dtype=cp.float64),zip(*(bundle(x,y,slot,E,F) for x,y in zip(z,i))))
 return measure_prepared(S,X,T,slot,N,fields)

def measure_prepared(S,X,T,slot,N,fields=(0.,10.,20.,30.)):
 B=len(S)
 assert S.shape==(B,61) and X.shape==(B,) and T.shape==(B,8,3)
 assert all(a.dtype==cp.float64 and a.flags.c_contiguous for a in (S,X,T))
 p=cp.zeros((B,12,N*N+5,6),dtype=cp.float64)
 w=cp.zeros((B,12,N*N,2),dtype=cp.float64)
 y=cp.zeros((B,4,3,2,2),dtype=cp.float64);bad=cp.zeros(B,dtype=cp.int32)
 b,n=np.int32(B),np.int32(N)
 def do(name,count,args):
  pace(cp)
  mod.get_function(name)(((count+127)//128,),(128,),args)
 angles=cp.asarray(np.deg2rad(np.broadcast_to(fields,(B,4))).copy())
 do("sample",B*12*(N*N+5),(S,T,b,n,np.int32(slot),angles,p,bad))
 do("wavefront",B*12*N*N,(p,X,b,n,w))
 do("overlap",B*24*128,(p,w,b,n,y))
 M=cp.linalg.norm(cp.mean(y,axis=2),axis=-1)
 score=cp.mean((1.-M)**2,axis=(1,2))
 score[bad>0]=cp.inf
 return score.get(),M.get()
def compare(label,N):
 q=json.loads(Path("models/"+label+".json").read_text())
 z,i=load(label)
 c,m=measure(z[None],i[None],q['slot'],q['efl'],q['fno'],N)
 ref=json.loads(Path("runs/auto_"+label+"_"+str(N)+".json").read_text())
 er=np.max(abs(np.array(ref['mtf'])[:,:,0]-m[0]))
 print(label,N,c[0],er)
 if er>1.e-8 or not np.isfinite(er):raise RuntimeError('GPU disagreement')
 return dict(tag=label,N=N,score=float(c[0]),max_mtf_delta=float(er))
def scan(tag,N,take=128):
 p=np.load('models/'+tag+'.npz')
 z=p['z'][:take];i=p['I'][:take]
 E=float(p['efl']);F=float(p['fno']);slot=int(p['slot'])
 chunk=max(1,min(32,180000//(N*N)))
 out=[]
 for a in range(0,len(z),chunk):
  c,v=measure(z[a:a+chunk],i[a:a+chunk],slot,E,F,N)
  for j,t in enumerate(c):out.append([float(t),a+j,v[j].tolist()])
 out.sort()
 print(tag,'top 5',[(r[0],r[1])for r in out[:5]])
 for j,(score,k,v) in enumerate(out[:4]):save('pick'+tag+'_'+str(j),z[k],i[k],slot,E,F,screen_score=score)
 Path('runs/'+tag+'_screen_'+str(N)+'.json').write_text(json.dumps(out))
if __name__=='__main__':
 print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'dtype',cp.float64)
 if sys.argv[1]=='check':
  data=[compare(t,N) for t in sys.argv[2:] for N in [256,512]]
  Path('runs/screen_check_'+'_'.join(sys.argv[2:])+'.json').write_text(json.dumps(data,indent=2))
 else:
  for t in sys.argv[2:]:scan(t,int(sys.argv[1]))
