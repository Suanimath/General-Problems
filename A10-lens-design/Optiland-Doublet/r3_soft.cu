// Local, geometry-profiled quadratic cost of a glass. The reference
// distribution is uniform over exact distinct spectra, not catalogue names.
extern "C" __global__ void gibbs(const double *h,const double *ref,
        const double *U,const double *A,const double *b,const int K,
        const double temp,const double quart,int flag,double *mix,int *arg){
    int i=blockIdx.x,t=threadIdx.x;
    __shared__ double w[7][128];
    __shared__ int idx[128];
    const double *v=h+3*i,*H=A+9*i,*d=b+3*i;
    double best=1.e90;int hit=-1;
    for(int k=t;k<K;k+=128){
        const double *a=U+3*k;
        if((a[1]-ref[i])*flag<=0.)continue;
        double x=a[0]-v[0],y=a[1]-v[1],z=a[2]-v[2],r=x*x+y*y+z*z;
        double e=x*(H[0]*x+H[1]*y+H[2]*z+2.*d[0])+
                 y*(H[3]*x+H[4]*y+H[5]*z+2.*d[1])+
                 z*(H[6]*x+H[7]*y+H[8]*z+2.*d[2])+quart*r*r;
        if(e<best){hit=k;best=e;}
    }
    w[0][t]=best;idx[t]=hit;__syncthreads();
    for(int n=64;n>0;n/=2){
        if(t<n&&w[0][t+n]<w[0][t]){w[0][t]=w[0][t+n];idx[t]=idx[t+n];}
        __syncthreads();
    }
    best=w[0][0];hit=idx[0];__syncthreads();
    if(!t)arg[i]=hit;
    if(hit<0)return;
    if(temp<=0.){
        if(!t){
            for(int j=0;j<3;j++)mix[5*i+j]=U[3*hit+j];
            mix[5*i+3]=1.;mix[5*i+4]=best;
        }
        return;
    }
    double u=0.,v0=0.,v1=0.,v2=0.,w2=0.;
    for(int k=t;k<K;k+=128){
        const double *a=U+3*k;
        if((a[1]-ref[i])*flag<=0.)continue;
        double x=a[0]-v[0],y=a[1]-v[1],z=a[2]-v[2],r=x*x+y*y+z*z;
        double e=x*(H[0]*x+H[1]*y+H[2]*z+2.*d[0])+
                 y*(H[3]*x+H[4]*y+H[5]*z+2.*d[1])+
                 z*(H[6]*x+H[7]*y+H[8]*z+2.*d[2])+quart*r*r;
        double m=(e-best)/temp;
        if(m>40.)continue;
        double p=exp(-m);
        u+=p;v0+=p*a[0];v1+=p*a[1];v2+=p*a[2];w2+=p*p;
    }
    w[0][t]=u;w[1][t]=v0;w[2][t]=v1;w[3][t]=v2;w[4][t]=w2;
    __syncthreads();
    for(int n=64;n>0;n/=2){
        if(t<n)for(int j=0;j<5;j++)w[j][t]+=w[j][t+n];
        __syncthreads();
    }
    if(!t){
        for(int j=0;j<3;j++)mix[5*i+j]=w[j+1][0]/w[0][0];
        mix[5*i+3]=w[0][0]*w[0][0]/w[4][0];mix[5*i+4]=best;
    }
}

