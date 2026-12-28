"""Complete models whose pair/triple sets exceeded the first pass's memory cap.
Eliminate the fourth material by an orthogonal basis; query a 3-D ball in sorted
catalogue coordinates. Use bounded batches and retain the best leaves for tracing.
"""
from exact4 import *
code=r"""
extern "C" __global__ void query(const double* first,const double* third,
 const double* last,double cut2,int n,int cap,int* hits,int* idx,double* values) {
 int j=blockIdx.x;
 const double* x=first+13*j;
 for(int k=threadIdx.x;k<n;k+=blockDim.x){
  const double* z=third+13*k;
  double e=0.;
  #pragma unroll
  for(int h=0;h<10;h++){double a=x[h]+z[h];e+=a*a;}
  if(e>cut2+1.e-8)continue;
  double r=sqrt(fmax(0.,cut2+1.e-8-e));
  double a=x[10]+z[10],b=x[11]+z[11],c=x[12]+z[12];
  int L=0,U=n;
  while(L<U){
   int M=(L+U)/2;
   if(last[3*M]< -a-r)L=M+1;
   else U=M;
  }
  for(int l=L;l<n;l++){
   double p=last[3*l]+a;
   if(p>r)break;
   double q=last[3*l+1]+b,t=last[3*l+2]+c;
   double score=e+p*p+q*q+t*t;
   if(score<=cut2+1.e-10){
    int rank=atomicAdd(hits,1);
    if(rank<cap){
     idx[3*rank]=j;idx[3*rank+1]=k;idx[3*rank+2]=l;
     values[rank]=score;
    }
   }
  }
 }
}
"""
query=cp.RawKernel(code,'query')
def matrices(Q,H,order):
 i,j,k,l=order
 P=np.linalg.qr(Q[:,l*3:l*3+3],mode='complete')[0]
 W=H[l]@Q[:,l*3:l*3+3].T
 U=W@P[:,:3];S=np.linalg.svd(U-U.mean(0),full_matrices=False)[2]
 M=np.column_stack((P[:,3:],P[:,:3]@S.T))
 R=Q.T@M
 assert abs(M.T@M-np.eye(13)).max()<1.e-12
 W=W@M;assert abs(W[:,:10]).max()<1.e-10
 V=[H[a]@R[3*a:3*a+3]for a in [i,j,k]]
 V[0]+=R[-1];idx=W[:,10].argsort()
 X,Y,Z=map(cp.asarray,V)
 return X,Y,cp.ascontiguousarray(Z),cp.asarray(W[idx,10:].copy()),idx
def gather(Q,H,cut,order,retain=1400):
 n=len(H[0]);i,j,k,l=order
 X,Y,Z,W,sort=matrices(Q,H,order)
 a,b=projected(Q,H,[i,j])
 pace(cp);u,v=cp.nonzero(distances(a,b)<=cut**2+1.e-8)
 cap=131072
 hits=cp.zeros(1,cp.int32);idx=cp.empty((cap,3),cp.int32);scores=cp.empty(cap)
 keep=np.empty((0,4),dtype=int);best=np.empty(0)
 count=0;offset=0;size=1024
 while offset<len(u):
  length=min(size,len(u)-offset);sl=slice(offset,offset+length)
  pace(cp);hits.fill(0)
  first=cp.ascontiguousarray(X[u[sl]]+Y[v[sl]])
  query((length,),(128,),(first,Z,W,np.float64(cut*cut),np.int32(n),np.int32(cap),hits,idx,scores))
  num=int(hits.get()[0])
  if num>cap:
   if size<=1:raise RuntimeError('too many entries for one anchor pair')
   size//=2;continue
  if num:
   q=idx[:num].get();f=scores[:num].get();ij=q[:,0]+offset
   raw=np.column_stack((u[ij].get(),v[ij].get(),q[:,1],sort[q[:,2]]))[:,np.argsort(order)]
   v0=np.column_stack([H[a,raw[:,a]]for a in range(4)])
   actual=np.linalg.norm(v0@Q[:,:12].T+Q[:,-1],axis=1)
   assert abs(actual**2-f).max()<2.e-9
   mask=actual<=cut;count+=int(mask.sum())
   c=np.r_[best,actual[mask]];k0=np.argsort(c)[:retain]
   keep=np.vstack((keep,raw[mask]))[k0];best=c[k0]
  offset+=length
 return keep,best,count,len(u)
def test_range():
 rng=np.random.default_rng(20261227)
 for n in (8,15,22):
  Q=np.linalg.qr(rng.normal(size=(13,13)),mode='r')
  H=rng.normal(size=(4,n,3))
  cut=6.2
  full,ref,_=feasible(Q,H,cut,maxrows=1000000)
  for order in [[0,2,3,1],[1,3,2,0]]:
   p,v,nv,_=gather(Q,H,cut,order,retain=1000000)
   assert nv==len(full) and np.array_equal(p,full) and np.max(abs(v-ref))<1.e-9
   print('small exact check',n,order,nv)
def run_range(tag):
 test_range()
 original=json.loads(Path('runs/sub2_sublevel.json').read_bytes())
 X,I,labels=anchors(12)
 u=unique()
 prior=set()
 for key in ['scan','qt','meet','combine','shellair','tricolor','block','treeA','treeB','sub2']:
  file=Path('models/'+key+'_ranks.npz')
  if file.exists():prior.update(map(tuple,np.load(file)['I']))
 pace(cp)
 gy=optical(cp.asarray(X),cp.zeros(1),7,True,1.,1.,4).get()
 choices=[];table=[]
 for record in original:
  # Revisit some of the completed models as regression controls.
  if record['finished'] and record['anchor']not in ['bassarab','pmk']:continue
  j=list(labels).index(record['anchor']);s=record['schedule']
  Q,T=profile4(gy[j],*settings[s],list(range(4)))
  H=h[u][None]-X[j,31:].reshape(4,3)[:,None,:]
  idx,c,n,initial=gather(Q,H,record['cut'],record['order'])
  assert initial==record['initial']
  J=np.tile(I[j],(len(idx),1));J[:,2:]=u[idx]
  rec=dict(anchor=str(labels[j]),schedule=s,count=n,initial=initial,cut=record['cut'],best=c[0] if len(c) else None,earlier_complete=record['finished'],top_64_glass_ids=J[:64].tolist(),top_64_cost_um=c[:64].tolist())
  print(labels[j],s,initial,n,rec['best'])
  if record['finished']:
   assert n==record['count']
   if n:assert abs(c[0]-record['best'])<1.e-8
  table.append(rec)
  if record['finished'] or not n:continue
  keep=[]
  for k,row in enumerate(J):
   if tuple(row) in prior:continue
   keep.append(k);prior.add(tuple(row))
   if len(keep)>=398:break
  if not keep:continue
  J=J[keep];c=c[keep]
  dv=np.column_stack((h[J[:,2:]].reshape(-1,12)-X[j,31:],np.ones(len(J))))@T.T
  step=np.max(abs(dv)*np.r_[[1.]*12,[.35]*12,[1.]],axis=1)
  size=np.minimum(1.,1.35/np.maximum(step,1.e-12))
  Z=transport(X[j,:25]+dv*size[:,None],np.full_like(G[J],1.65),G[J])
  choices.append((Z,J,c))
  Path('runs/'+tag+'_partial.json').write_text(json.dumps(table,indent=2))
 Path('runs/'+tag+'_sublevel.json').write_text(json.dumps(table,indent=2))
 print('new designs',sum(len(a[0]) for a in choices))
 if choices:
  Z,J,c=map(np.concatenate,zip(*choices))
  np.savez('models/'+tag+'_raw.npz',z=Z,I=J,pred=c)
  sweep(Z,J,tag,min(len(Z),1220))
if __name__=='__main__':run_range(sys.argv[1])

