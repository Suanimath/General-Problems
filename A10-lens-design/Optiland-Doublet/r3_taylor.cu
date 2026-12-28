// Taylor coefficients in R[t]/(t^(ORDER+1)). Coefficients include 1/k!.
// This header is followed by the same forward/adjoint code as r3_jet.cu.
#define R3_TAYLOR
#define DEV __device__ __forceinline__
struct D {
    double a[ORDER+1];
    DEV D(){}
    DEV D(double x){a[0]=x;
        #pragma unroll
        for(int i=1;i<=ORDER;i++)a[i]=0.;
    }
    DEV D(double x,double y):D(x){a[1]=y;}
};
DEV D operator+(D x,D y){
    #pragma unroll
    for(int i=0;i<=ORDER;i++)x.a[i]+=y.a[i];
    return x;
}
DEV D operator-(D x,D y){
    #pragma unroll
    for(int i=0;i<=ORDER;i++)x.a[i]-=y.a[i];
    return x;
}
DEV D operator-(D x){
    #pragma unroll
    for(int i=0;i<=ORDER;i++)x.a[i]=-x.a[i];
    return x;
}
DEV D operator*(D x,D y){
    D z;
    #pragma unroll
    for(int i=0;i<=ORDER;i++){
        double a=x.a[0]*y.a[i];
        #pragma unroll
        for(int j=1;j<=i;j++)a+=x.a[j]*y.a[i-j];
        z.a[i]=a;
    }
    return z;
}
DEV D inv(D x){
    D y;
    y.a[0]=1./x.a[0];
    #pragma unroll
    for(int i=1;i<=ORDER;i++){
        double a=x.a[i]*y.a[0];
        #pragma unroll
        for(int j=1;j<i;j++)a+=x.a[j]*y.a[i-j];
        y.a[i]=-a*y.a[0];
    }
    return y;
}
DEV D root(D x){
    D y;
    y.a[0]=sqrt(x.a[0]);
    double v=.5/y.a[0];
    #pragma unroll
    for(int i=1;i<=ORDER;i++){
        double a=x.a[i];
        #pragma unroll
        for(int j=1;j<i;j++)a-=y.a[j]*y.a[i-j];
        y.a[i]=a*v;
    }
    return y;
}
DEV D warp_sum(D z){
    #pragma unroll
    for(int d=16;d;d/=2){
        #pragma unroll
        for(int j=0;j<=ORDER;j++)z.a[j]+=__shfl_down_sync(0xffffffff,z.a[j],d);
    }
    return z;
}
DEV void material(const double *a,const double*d,D &n,D *out){
    n=D(a[0],d[0]);
    D disp,s(a[2],d[2]);
    disp.a[0]=exp(-a[1]);
    #pragma unroll
    for(int j=1;j<=ORDER;j++)disp.a[j]=-d[1]*disp.a[j-1]/double(j);
    disp=(n-1.)*disp;
    out[0]=n+disp*(1.-s);
    out[1]=n;
    out[2]=n-disp*s;
}
DEV void scales(D n,D m,D* w){
    w[0]=w[1]=(n.a[0]-1.)*inv(n-1.);
    w[2]=(m.a[0]-1.)*inv(m-1.);
    w[3]=n*(1./n.a[0]);
    w[4]=D(1.);
    w[5]=m*(1./m.a[0]);
    w[6]=D(1.);
}
extern "C" __global__ void physical(const D *x,const double* a,const double*d,
                                     double f,int count,D* raw,D* history){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count)return;
    x+=7*j;raw+=14*j;history+=6*j;
    D n,m,w[7];
    material(a,d+6*j,n,raw+8);material(a+3,d+6*j+3,m,raw+11);
    scales(n,m,w);
    D ni[4]={1.,n,1.,m};
    D A=1.,P=0.;
    #pragma unroll
    for(int h=0;h<3;h++){
        D c=x[h]*w[h]*.01;
        D t=x[h+3]*w[h+3]*10.;
        raw[h]=c;raw[4+h]=t;
        P=P-c*(ni[h+1]-ni[h])*A;
        history[2*h]=A;history[2*h+1]=P;
        A=A+t*P*inv(ni[h+1]);
    }
    raw[3]=(P+1./f)*inv((1.-m)*A);
    raw[7]=A*f+x[6]*.1;
}
extern "C" __global__ void gradient(const D* raw,const D* h,const D* result,
                                    const double* units,double f,int count,int k,double *output){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count)return;
    raw+=14*j;h+=6*j;result+=45*j;output+=7*j;
    D n=raw[9],m=raw[12],w[7];
    scales(n,m,w);
    D ni[4]={1.,n,1.,m},dc[4],dt[4];
    #pragma unroll
    for(int z=0;z<4;z++){
        dc[z]=result[z+1]+result[z+16]+result[z+31];
        dt[z]=result[z+5]+result[z+20]+result[z+35];
    }
    D A=h[4]+raw[6]*h[5]*inv(m);
    D dp=dc[3]*inv((1.-m)*A);
    D da=f*dt[3]-dc[3]*raw[3]*inv(A);
    #pragma unroll
    for(int z=2;z>=0;z--){
        D dn=ni[z+1]-ni[z],u=inv(ni[z+1]);
        dt[z]=dt[z]+h[2*z+1]*da*u;
        dp=dp+raw[z+4]*da*u;
        dc[z]=dc[z]-dn*h[2*z]*dp;
        da=da-dn*raw[z]*dp;
    }
    #pragma unroll
    for(int z=0;z<3;z++){
        output[z]=.005*units[z]*(w[z]*dc[z]).a[k];
        output[z+3]=5.*units[z+3]*(w[z+3]*dt[z]).a[k];
    }
    output[6]=.05*units[6]*dt[3].a[k];
}
extern "C" __global__ void correct(D*x,const double *rhs,const double *inverse,int count,int k){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count*7)return;
    double eta=0.;
    #pragma unroll
    for(int i=0;i<7;i++)eta+=inverse[(j%7)*7+i]*rhs[j/7*7+i];
    x[j].a[k]=eta;
}
