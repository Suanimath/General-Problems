// One physical generation per input. The integer work ledger includes
// all failed and nonphysical directions. No CPU-generated lens proposals.
extern "C" __global__ void one_ray(const double*g,const double*par,const double*rnd,
             int n,int mode,double*out,double*used,int*count,int*changed){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    double*o=out+39*i,*q=used+9*i;
    for(int j=0;j<9;j++)q[j]=par[9*i+j];
    changed[i]=mode&&bias::choose(g+6*i,q,rnd+4*i,mode,nullptr);
    count[i]=meritpath::propose(g+6*i,q,o,nullptr,1);
}

extern "C" __global__ void quasi(const double*g,int M,const double*base,const double*phase,
        int m0,int n,const double*target,int order,int law,int mode,double*out,double*used,
        int*count,int*changed){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    int p=i%M,k=i/M+m0;
    double h[12];
    for(int j=0;j<12;j++){
        double u=base[k*12+j]+phase[p*12+j];
        h[j]=u>=1.?u-1.:u;
    }
    double*q=used+i*9;
    q[0]=target[0];q[1]=target[1];
    q[2]=-(.12+.78*h[0]);q[3]=(.4+3.6*h[1])*(order?-1.:1.);
    q[4]=-1.3+2.6*h[2];
    for(int j=0;j<4;j++)q[5+j]=target[2+j];
    if(law==1){
        q[5]=(2.*h[4]-1.)*.0025;
        q[6]=(2.*h[5]-1.)*.0030;
        q[7]=(2.*h[6]-1.)*.00009;
        q[8]=(2.*h[7]-1.)*.00009;
    }
    changed[i]=mode&&bias::choose(g+6*p,q,h+8,mode,nullptr);
    count[i]=meritpath::propose(g+6*p,q,out+i*39,nullptr,1);
}

