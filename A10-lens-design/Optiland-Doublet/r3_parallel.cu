// The historical finite-difference selector with parallel ray evaluation.
// Compiled after model.cpp, so the real ray path uses the same pass().
extern "C" __global__ void direct(const double *z,const double *glass,const double *nodes,
                                    const double *angles,int N,double *out){
    int fi=blockIdx.x%3,j=blockIdx.x/3,t=threadIdx.x;
    int k=t/N,id=t%N;
    z+=9*j;glass+=6*j;out+=blockIdx.x*6*N;
    double c[4]={z[0]*.01,z[1]*.01,z[2]*.01,0.};
    double d[4]={z[3]*10,z[4]*10,z[5]*10,0.};
    double n[4]={1.,glass[1],1.,glass[4]};
    double A=1.,C=0.,f=100.+z[8];
    #pragma unroll
    for(int i=0;i<3;i++){
        C-=c[i]*(n[i+1]-n[i])*A;
        A+=d[i]/n[i+1]*C;
    }
    c[3]=(C+1./f)/(A*(1.-n[3]));d[3]=f*A+.1*z[6];
    __shared__ double val[192];
    double x=0.,y=0.,u=0.;
    if(k<3){
        double sa=angles[2*fi],ca=angles[2*fi+1];
        Ray q={nodes[3*id]*6.25,nodes[3*id+1]*6.25,0.,sa,ca};
        double rr=0.;
        double nu[4]={1./glass[k],glass[k],1./glass[k+3],glass[k+3]};
        #pragma unroll
        for(int j=0;j<4;j++)if(!pass(q,c[j],d[j],nu[j],rr)){q.x=1.e30;break;}
        x=q.x;y=q.y;u=nodes[3*id+2];
    }
    val[t]=u*y/3.;
    __syncthreads();
    // Matching the serial summation order this way would waste a full
    // warp. A block-wide fixed tree only changes roundoff.
    for(int a=128;a>0;a/=2){
        if(t<a&&t+a<192)val[t]+=val[t+a];
        __syncthreads();
    }
    if(k<3){
        double scale=sqrt(u)/3.;
        out[2*t]=1.e3*(scale*x);
        out[2*t+1]=1.e3*(scale*(y-val[0]));
    }
}
extern "C" __global__ void stencil(const double *y,const int *pair,int size,double h,double *result){
    int j=blockIdx.x,t=threadIdx.x;
    int a=pair[j*2],b=pair[j*2+1];
    double prod=0.,corr=0.,g=0.,E=0.;
    for(int i=t;i<size;i+=blockDim.x){
        const double*v=y+i;
        double r=v[0],p=v[size*(a+1)],m=v[size*(a+14)];
        double x=(p-m)/ (2.*h);
        double z=(v[size*(b+1)]-v[size*(b+14)])/(2.*h);
        double w=a==b?(p+m-2.*r):.25*((v[size*(27+j)]+v[size*(105+j)])-
                                           v[size*(183+j)]-v[size*(261+j)]);
        prod+=x*z;corr+=w*r;
        if(a==b){g+=x*r;E+=r*r;}
    }
    __shared__ double v[4][128];
    v[0][t]=prod;v[1][t]=corr;v[2][t]=g;v[3][t]=E;
    __syncthreads();
    for(int i=64;i>0;i/=2){
        if(t<i){
            #pragma unroll
            for(int l=0;l<4;l++)v[l][t]+=v[l][t+i];
        }
        __syncthreads();
    }
    if(t==0){
        double r=v[0][0]+v[1][0]/(h*h);
        result[14+13*a+b]=result[14+13*b+a]=r;
        if(a==b){
            result[a+1]=v[2][0];
            if(a==0)result[0]=v[3][0];
        }
    }
}
