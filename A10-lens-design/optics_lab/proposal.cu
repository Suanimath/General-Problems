// Same coverage for both arms: keep an optimum for each first-glass ID,
// then take the best IDs in each interleaved catalog stratum on device.
__device__ inline bool better(double x,int i,double y,int j){
    return x<y || (x==y && i<j);
}
extern "C" __global__ void pair_project(const double* a,const double* b,const double* energy,
        int n,int doublet,const double* penalties,int count,double* score,int* ids) {
    int r=blockIdx.x/n,i=blockIdx.x%n,u=threadIdx.x;
    if(r>=count)return;
    const double* x=a+6*i;
    double v=1.e80,z=1.e80;
    int j0=-1,j1=-1;
    if(x[5]>0.){
        for(int j=u;j<n;j+=128){
            const double* y=b+6*j;
            if(!(y[5]>0.)||(doublet && x[4]<=y[4]))continue;
            double radius=x[3]+y[3];
            double e=0.;
            for(int h=0;h<3;h++){
                double change=x[h]+y[h];
                double factor=1.+.5*change/energy[h];
                e+=energy[h]*factor*factor;
            }
            // Three groupwise first variations with a quadratic penalty
            // on extrapolation; other orthogonal components are unmodelled.
            e=e/(energy[0]+energy[1]+energy[2])+penalties[r]*radius;
            if(better(radius,j,v,j0)){v=radius;j0=j;}
            if(better(e,j,z,j1)){z=e;j1=j;}
        }
    }
    __shared__ double cost[2][128];
    __shared__ int opt[2][128];
    cost[0][u]=v;cost[1][u]=z;opt[0][u]=j0;opt[1][u]=j1;
    __syncthreads();
    for(int h=64;h;h/=2){
        if(u<h){
            for(int m=0;m<2;m++){
                if(better(cost[m][u+h],opt[m][u+h],cost[m][u],opt[m][u])){
                    cost[m][u]=cost[m][u+h];opt[m][u]=opt[m][u+h];
                }
            }
        }
        __syncthreads();
    }
    if(u<2){
        int k=(2*r+u)*n+i;
        score[k]=cost[u][0];
        ids[k]=opt[u][0];
    }
}
