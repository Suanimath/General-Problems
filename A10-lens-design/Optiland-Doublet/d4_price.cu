// Exact finite comparison over catalogue pairs using one CTA per first glass.
// Direction sign must agree with V2-V1. No interpolated glass here.
extern "C" __global__ void minimize_pair(const double*glass,int M,const double*par,int sign,double*val,int*which){
    int i=blockIdx.x,lane=threadIdx.x;
    if(i>=M)return;
    const double *a=glass+4*i;
    double x=a[0]-par[0],y=a[1]-par[1],z=a[2]-par[2];
    const double *Q=par+12;
    double e=par[6]*x+par[7]*y+par[8]*z+
        x*(Q[0]*x+Q[1]*y+Q[2]*z)+y*(Q[6]*x+Q[7]*y+Q[8]*z)+z*(Q[12]*x+Q[13]*y+Q[14]*z);
    double p=par[9]+2.*(x*Q[3]+y*Q[9]+z*Q[15]);
    double q=par[10]+2.*(x*Q[4]+y*Q[10]+z*Q[16]);
    double r=par[11]+2.*(x*Q[5]+y*Q[11]+z*Q[17]);
    double best=1.e100;int idx=-1;
    for(int j=lane;j<M;j+=256){
        const double *b=glass+4*j;
        if((b[3]-a[3])*sign<=0.)continue;
        double u=b[0]-par[3],v=b[1]-par[4],w=b[2]-par[5];
        double k=e+u*(p+Q[21]*u+2.*(Q[22]*v+Q[23]*w))+
            v*(q+Q[28]*v+2.*Q[29]*w)+w*(r+Q[35]*w);
        if(k<best){best=k;idx=j;}
    }
    __shared__ double elements[256];
    __shared__ int indices[256];
    elements[lane]=best;indices[lane]=idx;
    __syncthreads();
    for(int step=128;step;step>>=1){
        if(lane<step&&elements[lane+step]<elements[lane]){
            elements[lane]=elements[lane+step];
            indices[lane]=indices[lane+step];
        }
        __syncthreads();
    }
    if(!lane){val[i]=elements[0];which[i]=indices[0];}
}

