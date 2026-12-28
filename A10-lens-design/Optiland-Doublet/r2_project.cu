// Conditional minimization on the exact frozen glass records. The 7x7 Gram
// matrix is formed after eliminating seven geometry changes at fixed focal length.
extern "C" __global__ void closest(
    const double *table, const double *centres, const double *gram,
    const int *reverse, int M, double rho, double *cost, int *partner) {
  int h=blockIdx.x/(2*M), i=blockIdx.x%M, flip=(blockIdx.x/M)%2;
  int t=threadIdx.x;
  const double *v=centres+h*6,*K=gram+h*49;
  double best=1.e60;
  int select=-1;
  for(int j=t;j<M;j+=blockDim.x){
    const double *a=table+4*(flip?j:i),*b=table+4*(flip?i:j);
    if(a[3]==b[3] || (a[3]>b[3])!=bool(reverse[h])) continue;
    double d[7]={1.,a[0]-v[0],a[1]-v[1],a[2]-v[2],b[0]-v[3],b[1]-v[4],b[2]-v[5]};
    double err=0.;
    #pragma unroll
    for(int m=0;m<7;m++){
      double dot=0.;
      #pragma unroll
      for(int k=0;k<7;k++)dot+=K[m*7+k]*d[k];
      err+=d[m]*dot;
    }
    double r2=d[1]*d[1]+d[4]*d[4]+.6*(d[2]*d[2]+d[5]*d[5])+.18*(d[3]*d[3]+d[6]*d[6]);
    err+=rho*r2*r2;
    if(err<best){best=err;select=j;}
  }
  __shared__ double s[128];
  __shared__ int p[128];
  s[t]=best;p[t]=select;
  __syncthreads();
  for(int w=64;w;w/=2){
    if(t<w && s[t+w]<s[t]){s[t]=s[t+w];p[t]=p[t+w];}
    __syncthreads();
  }
  if(t==0){cost[blockIdx.x]=s[0];partner[blockIdx.x]=p[0];}
}
