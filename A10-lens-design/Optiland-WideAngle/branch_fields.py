"""Off-axis CUDA FP64 independent diagnostics, on frozen designs."""
from screen import *
absorb.update(json.loads(Path('runs/bulk_power.json').read_text())['known'])
import resource
def evaluate(label,N,step):
 cfg=json.loads(Path('models/'+label+'.json').read_text());z,i=load(label)
 a=np.linspace(0.,30.,round(30./step)+1)
 t=np.pad(a,(0,-len(a)%4),mode='edge').reshape(-1,4)
 h=max(1,min(8,148000//(N*N)));results=[]
 for start in range(0,len(t),h):
  f=t[start:start+h]
  c,m=measure(np.tile(z,(len(f),1)),np.tile(i,(len(f),1)),cfg['slot'],cfg['efl'],cfg['fno'],N,f)
  assert np.all(np.isfinite(c));results.append(m)
 M=np.concatenate(results).reshape(-1,2)[:len(a)]
 ix=np.rint(np.arange(0.,30.1,10.)/step).astype(int)
 old=Path("runs/auto_"+label+"_"+str(N)+".json")
 if not old.exists():old=Path("runs/"+label+"_"+str(N)+".json")
 ref=json.loads(old.read_text())
 err=float(abs(M[ix]-np.array(ref['mtf'])[:,:,0]).max())
 assert err<1.e-8
 key='runs/'+(''if label.startswith('branch_')else'branch_')+label+'_angles_'+str(N)
 np.savetxt(key+'.csv',np.column_stack([a,M]),header='angle_deg,tangential,sagittal',delimiter=',',comments='',fmt='%.12g')
 j=np.argmin(M,axis=0)
 result=dict(label=label,N=N,step=step,count=len(a),official_fields_vs_cpp_max_error=err,
             min_T=float(M[j[0],0]),min_T_angle=float(a[j[0]]),min_S=float(M[j[1],1]),min_S_angle=float(a[j[1]]),
             mean_MTF=float(M.mean()),angle_uniform_loss=float(np.mean((1-M)**2)),standard_loss=float(np.mean((1.-M[ix])**2)),
             peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
 print(result)
 Path(key+'.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':
 print('CUDA device',cp.cuda.runtime.getDeviceProperties(0)['name'],cp.float64)
 for label in sys.argv[3:]:evaluate(label,int(sys.argv[1]),float(sys.argv[2]))
