// Min-plus message. Every block owns one state of the receiving glass.
// Costs and comparisons use binary64. A tie goes to the smaller index.
extern "C" __global__ void leave(const double *cost, const double *edge,
                                double beta, int n, double *price, int *child){
   int j=blockIdx.x;
   int lane=threadIdx.x;
   const double *row=edge+j*n;
   double best=1.e300;
   int id=n;
   for(int k=lane;k<n;k+=blockDim.x){
       double c=cost[k]+beta*row[k];
       if(c<best){best=c;id=k;}
   }
   __shared__ double p[128];
   __shared__ int a[128];
   p[lane]=best;a[lane]=id;
   __syncthreads();
   for(int d=64;d>0;d>>=1){
       if(lane<d&&(p[lane+d]<p[lane]||(p[lane+d]==p[lane]&&a[lane+d]<a[lane]))){
           p[lane]=p[lane+d];a[lane]=a[lane+d];
       }
       __syncthreads();
   }
   if(lane==0){price[j]=p[0];child[j]=a[0];}
}

