"""Exact endpoint score decomposition with a six-factor Shapley average.

Unphysical counterfactuals are evaluated only in a common normalized
pupil, after tracing each physical endpoint independently.
"""
from branch_refine import *
import csv,math,resource
labels=['launch_width','field_derivative','aberration_correction','amplitude','phase','color_registration']
def read(key):
 p=key if key.startswith('branch_') else 'branch_'+key
 return list(csv.DictReader(open('runs/'+p+'_invariant.csv')))
def extract(args,sample,t,w,mask,N):
 s,stop,a=args
 test=beam(s,stop,a,t,w,sample)
 _,_,X=para(s,stop);phase=np.exp(2j*np.pi*path(test[5:],test[0],X)/wl[w])
 amplitude=test[5:,5]
 width=np.array([test[2,3]-test[1,3],test[4,2]-test[3,2]])
 return amplitude,phase,test[0,:2],width

def compute(first,second,N=256):
 args=[get(k)for k in (first,second)]
 inv=[read(k)for k in (first,second)]
 probes=np.array([[0,0],[0,1],[0,-1],[1,0],[-1,0]],float)
 pix,mask=pixels(N);sample=np.vstack([probes,pix])
 combinations=np.arange(64)
 out=np.zeros((64,4,2),complex)
 for k,t in enumerate((0.,10.,20.,30.)):
  for w in (1,0,2):
   rays=[extract(a,sample,t,w,mask,N)for a in args]
   if w==1:chief=np.stack([r[2]for r in rays])
   regs=np.exp(-2j*np.pi*20.*(np.stack([r[2]for r in rays])-chief))
   pupils=[]
   for p in range(4):
    v=np.zeros((N,N),complex);v[mask]=rays[p%2][0]*rays[p//2][1]
    pupils.append(v)
   for ch in (0,1):
    q,wprime,res=[],[],[]
    for m in range(2):
     row=inv[m][6*k+2*w+ch]
     assert float(row['field_deg'])==t and row['direction']==('T','S')[ch]
     aq=float(row['launch_width_mm']);jac=float(row['image_height_derivative_mm'])
     du=rays[m][3][ch]
     assert abs(du-float(row['measured_du']))<1.e-10
     q.append(aq);wprime.append(1./jac);res.append(du*jac/aq)
    lag=np.array([(N-1)*wl[w]*20./(q[b&1]*wprime[(b>>1)&1]*res[(b>>2)&1])for b in range(8)])
    j=lag.astype(int);a=lag-j
    vals=np.empty((4,8),complex)
    for p,v in enumerate(pupils):
     V=v if ch==0 else v.T
     E=np.vdot(V,V).real
     corr=np.zeros(N,complex)
     for d in np.unique(np.r_[j,j+1]):corr[d]=np.vdot(V[d:],V[:-d])/E
     vals[p]=(1.-a)*corr[j]+a*corr[j+1]
    out[:,k,ch]+=vals[(combinations>>3)&3,combinations&7]*regs[combinations>>5,1-ch]/3.
 terms=(1.-abs(out))**2/8.;scores=terms.sum((1,2))
 shap=np.zeros((6,4,2))
 for j in range(6):
  for m in range(64):
   if m&(1<<j):continue
   weight=1./(6.*math.comb(5,m.bit_count()))
   shap[j]+=weight*(terms[m|(1<<j)]-terms[m])
 assert np.max(abs(shap.sum(0)+terms[0]-terms[-1]))<1.e-15
 official=[]
 for k,score in ((first,scores[0]),(second,scores[-1])):
  file=Path('models/'+k+'.report.json')
  if file.exists() and N in (256,512):
   rep=json.loads(file.read_text())
   if N==256:q=rep['score']
   else:
    vals=np.array([rep['mtf_convergence']['dense_'+j]for j in ('tangential','sagittal')]);q=np.mean((1.-vals)**2)
   assert abs(q-score)<1.e-9
   official.append(abs(q-score))
  else:official.append(None)
 impacts=shap.sum((1,2))
 data=dict(source=first,target=second,N=N,start=scores[0],end=scores[-1],net_change=scores[-1]-scores[0],
     absolute_error_from_official=official,effects=dict(zip(labels,impacts.tolist())),angles=[0,10,20,30],directions=['T','S'],
     effects_by_field={j:r.tolist()for j,r in zip(labels,shap)},hybrid_scores=scores.tolist(),
     peak_rss_MiB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
 key='branch_'+first.removeprefix('branch_')+'_to_'+second.removeprefix('branch_')
 Path('runs/'+key+'_'+str(N)+'_shapley.json').write_text(json.dumps(data,indent=2)+'\n')
 print(key,N,'direct',scores[0],scores[-1],'effects *1e6',np.round(impacts*1.e6,5),'residual',impacts.sum()+scores[0]-scores[-1],flush=True)
if __name__=='__main__':
 for spec in sys.argv[1:]:
  a,b,n=spec.split(',');compute(a,b,int(n))
