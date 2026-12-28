extern "C" __global__ void project_rays(const double*g,double*z,const double*s,
        int N,int mode,int steps,double*len,double*out,int*flag) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N)return;
    pivot::start(g+6*i,z+9*i,s+4*i,len+3*i);
    flag[i]=pivot::solve(g+6*i,z+9*i,len+3*i,out+13*i,mode,steps,nullptr);
}

