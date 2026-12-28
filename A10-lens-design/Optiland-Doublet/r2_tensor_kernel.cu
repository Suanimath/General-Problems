// Q rows are mean, first difference and centred second difference. This
// basis is orthonormal. The same transform is applied to finite-difference
// copies and to the unperturbed rays. No changes to the official evaluator.
__device__ __forceinline__ void wave3(double &a,double &b,double &c){
    double x=(a+b+c)*.57735026918962576451;
    double y=(a-c)*.70710678118654752440;
    double z=(a-2.*b+c)*.40824829046386301637;
    a=x;b=y;c=z;
}
extern "C" __global__ void spectralField(const double *z,const double *g,const int *s,
          const double *p,const double *path,int B,int N,int it,int reps,double *y,double eps) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=B*reps)return;
    int i=j/reps,h=j%reps,m=N*18+17;
    double x[9];
    for(int a=0;a<9;a++)x[a]=z[i*9+a]+(a+1==h?1.e-6:0.);
    double *out=y+j*m;
    const double *t=path+i*11;
    if(!calc(x,g+i*6,p,N,s[i],it,out,nullptr,eps,t[9],t[10])){
        for(int l=0;l<m;l++)out[l]=1.;
        return;
    }
    for(int l=0;l<2*N;l++){
        double v[9];
        #pragma unroll
        for(int k=0;k<9;k++)v[k]=out[l+k*2*N];
        wave3(v[0],v[1],v[2]);
        wave3(v[3],v[4],v[5]);
        wave3(v[6],v[7],v[8]);
        wave3(v[0],v[3],v[6]);
        wave3(v[1],v[4],v[7]);
        wave3(v[2],v[5],v[8]);
        #pragma unroll
        for(int k=0;k<9;k++)out[l+k*2*N]=v[k]*t[k];
    }
}
