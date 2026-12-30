// Frozen, common-reference, pupil-weighted mode for A_F - A_C.
// W column 23 is the exact derivative for 0.05 mm of common sensor shift.
// Half-pupil reflection enforces zero x centroid, while y requires projection.
extern "C" __global__ void reference_mode(const double* W,const double* nodes,I n,double* basis,double* diag){
 int f=blockIdx.x,t=threadIdx.x;
 const double* r=W+6*n*f;const double* U=r+23*30*n;
 double* v=basis+6*n*f;
 double* report=diag+8*f;
 double delta=0.;
 for(int k=0;k<6;k++){
    int axis=k%2,w=k/2;
    double mean=0.;
    for(int i=t;i<n;i+=blockDim.x)mean+=sqrt(nodes[3*i+2])*U[2*(w*n+i)+axis];
    mean=sumblock(mean);
    if(!axis)mean=0.;
    double a=0.,b=0.;
    for(int i=t;i<n;i+=blockDim.x){
       int j=2*(w*n+i)+axis;
       double u=U[j]-mean*sqrt(nodes[3*i+2]);
       a+=u*u;b+=u*r[j];v[j]=u;
    }
    a=fmax(1.e-18,sumblock(a));b=sumblock(b);
    double s=(w-1.)*(axis?-1.:1.);
    for(int i=t;i<n;i+=blockDim.x)v[2*(w*n+i)+axis]*=s/a;
    if(!t){report[k]=-50.*b/a;delta+=50.*s*b/a;}
 }
 __syncthreads();
 double norm=0.;
 for(int j=t;j<6*n;j+=blockDim.x)norm+=v[j]*v[j];
 norm=sqrt(sumblock(norm));
 for(int j=t;j<6*n;j+=blockDim.x)v[j]/=norm;
 if(!t){report[6]=delta;report[7]=norm;}
}
// The sign chooses emphasis or suppression. Orthogonal modes remain fixed.
// Linear transformation of each residual and every Jacobian column.
extern "C" __global__ void bias_mode(const double* z,double* W,const double* basis,I R,I n,double scale){
 int j=blockIdx.x/5,f=blockIdx.x%5,t=threadIdx.x;
 if(!f||z[(j/R)*STRIDE+51]!=1.)return;
 double* r=W+(j*5+f)*6*n;
 const double *u=basis+6*n*f;
 double h=0.;for(int k=t;k<6*n;k+=blockDim.x)h+=u[k]*r[k];
 h=sumblock(h);
 for(int k=t;k<6*n;k+=blockDim.x)r[k]+=(scale-1.)*h*u[k];
}
// Equalize both arms exactly, including initial damping and all material IDs.
extern "C" __global__ void pair_mode(double* z,I N,I use_redistribution){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=N)return;
 double* a=z+2*i*STRIDE,*b=a+STRIDE;
 for(int k=0;k<STRIDE;k++)if(k!=51){
   if(use_redistribution)a[k]=b[k];else b[k]=a[k];
 }
 a[51]=0.;b[51]=1.;
}
