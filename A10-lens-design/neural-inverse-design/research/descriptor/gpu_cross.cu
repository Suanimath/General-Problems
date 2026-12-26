// One warp per Cartesian pair. The first r*s lanes share a tensor product.
// No material pair is silently pruned or downcast.
extern "C" __global__ void mixed_metric(
    const double *A,const double *B,const double *pa,const double *pb,
    const double *X,const double *Y,const double *U,const double *T,const double *H,
    int m,int n,int k,int r,int s,double *out){
    int q=blockIdx.x*blockDim.x+threadIdx.x;
    int index=q/32,lane=q%32;
    if(index>=m*n)return;
    int i=index/n,j=index%n,d=r*s;
    double v=0.;
    for(int l=lane;l<k;l+=32){
        double a=A[i*k+l]+B[j*k+l];
        v+=a*a;
    }
    double z=lane<d?X[i*r+lane/s]*Y[j*s+lane%s]:0.;
    double w=lane<d?(U[i*d+lane]+T[j*d+lane]):0.;
    for(int l=0;l<d;++l){
        double t=__shfl_sync(0xffffffff,z,l);
        if(lane<d)w+=t*H[l*d+lane];
    }
    v+=w*z;
    #pragma unroll
    for(int l=16;l;l/=2)v+=__shfl_down_sync(0xffffffff,v,l);
    if(!lane)out[index]=v+pa[i]+pb[j];
}

