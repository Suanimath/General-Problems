// Transform the residual for continuation only. The final readout uses
// the unmodified residual and the ordinary official prescription.
extern "C" __global__ void transport(double *Y,const double *M,const double *goal,
    const double *weights,const int *ok,int size,int n,int dim){
    int row=blockIdx.x,tid=threadIdx.x;
    if(row>=size || ok[row]<=0)return;
    double *y=Y+row*(n+25);
    __shared__ double dot[9*64];
    double a[9]={};
    for(int j=tid;j<n;j+=64){
        double v=y[j];
        for(int g=0;g<dim;g++)a[g]+=v*M[g*n+j];
    }
    for(int g=0;g<dim;g++)dot[g*64+tid]=a[g];
    __syncthreads();
    for(int t=32;t>0;t>>=1){
        if(tid<t)for(int g=0;g<dim;g++)dot[g*64+tid]+=dot[g*64+tid+t];
        __syncthreads();
    }
    double base=weights[dim];
    for(int g=0;g<dim;g++)a[g]=(weights[g]-base)*dot[g*64]-weights[g]*goal[g];
    for(int j=tid;j<n;j+=64){
        double v=base*y[j];
        for(int g=0;g<dim;g++)v+=a[g]*M[g*n+j];
        y[j]=v;
    }
}
