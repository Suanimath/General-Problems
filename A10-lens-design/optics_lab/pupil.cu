// Appended to trace.cu. Integrate in squared radius, once per ring.
constexpr double TWO_PI=6.283185307179586476925286766559;
__device__ inline void legendre(int n,double x,double& p,double& dp) {
    double a=1.,b=0.;
    for(int k=1;k<=n;k++){
        double prev=b;b=a;
        a=((2.*k-1.)*x*b-(k-1.)*prev)/k;
    }
    p=a;
    dp=n*(x*a-b)/(x*x-1.);
}
extern "C" __global__ void rings(int nr,double* radial) {
    int i=threadIdx.x;
    if(i>=nr)return;
    double x=cos(.5*TWO_PI*(i+.75)/(nr+.5)),y,dp;
    for(int k=0;k<24;k++){
        legendre(nr,x,y,dp);
        double h=y/dp;
        x-=h;
        if(fabs(h)<2.e-16)break;
    }
    legendre(nr,x,y,dp);
    radial[2*i]=sqrt(.5*(x+1.));
    radial[2*i+1]=1./((1.-x*x)*dp*dp);
}
extern "C" __global__ void disk(const double* radial,int nr,int na,int rim,int offset,
        double* uvw) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int n=nr*na;
    if(i>n+rim)return;
    double r=0.,a=0.,wt=0.;
    if(i<n){
        r=radial[2*(i/na)];wt=radial[2*(i/na)+1]/na;
        a=TWO_PI*(i%na+(offset?.351:0.))/na;
    }else if(i<n+rim){
        // Nested rim grids include the cardinal meridians.
        r=1.;a=TWO_PI*(i-n)/rim;
    }
    uvw[3*i]=r*cos(a);uvw[3*i+1]=r*sin(a);uvw[3*i+2]=wt;
}
extern "C" __global__ void bundle(const double* rows,const double* alpha,int n,int stop,
        const double* pre,const double* fields,const double* uvw,int N,int first,int count,
        Observation* out,double* radii) {
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    if(u>=count)return;
    int i=first+u,w=(i/N)%3;
    const double* s=uvw+3*(i%N);
    Observation o={};
    aimed_ray(rows,alpha,n,stop,pre,w,fields[i/(3*N)],s[0],s[1],o,nullptr,radii+n*i);
    out[i]=o;
}
