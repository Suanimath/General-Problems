// Orthogonal colour contrasts on the full weighted ray vectors.
// Called *after* elimination of the same physical detector for all rays.
// Factor order: F-C focus, d vs FC focus, F-C centroid, d vs FC centroid.
// These factors multiply residuals, not squared residuals.
// This header is used only in the search, never in the challenge judge.
#ifdef __CUDACC__
#define D5CM __device__ __forceinline__
#else
#define D5CM inline
#endif
D5CM bool d5colour(double* y,const double* w,const double* P,int n,
                    double f1,double f2,double h1,double h2) {
    for (int j=0;j<3;++j) {
        double a[3]={},b[3]={},l[3]={},t[3]={};
        for(int k=0;k<3;++k){
            const int offset=(j*3+k)*2*n;
            double ak=0.,bk=0.,lk=0.,tk=0.;
            for(int i=0;i<n;++i) {
                const int p=offset+2*i;
                const double d=sqrt(P[3*i+2]),x=w[p],v=w[p+1];
                lk+=d*y[p+1];tk+=d*v;
                ak+=x*x+v*v;bk+=y[p]*x+y[p+1]*v;
            }
            l[k]=lk;t[k]=tk;a[k]=ak-tk*tk;b[k]=bk-lk*tk;
            if(!(a[k]>1.e-16))return false;
        }
        const double fc=(b[0]+b[2])/(a[0]+a[2]),mid=(b[0]+b[1]+b[2])/(a[0]+a[1]+a[2]);
        const double lc=(l[0]+l[2])*.5,lm=(l[0]+l[1]+l[2])/3.;
        for(int k=0;k<3;++k) {
            const int offset=(j*3+k)*2*n;
            const double c0=k==1?b[k]/a[k]:fc,m0=k==1?l[k]:lc;
            const double u=(b[k]/a[k]-c0)*(f1-1.)+(c0-mid)*(f2-1.);
            const double v=(l[k]-m0)*(h1-1.)+(m0-lm)*(h2-1.);
            for(int i=0;i<n;++i) {
                const int p=offset+2*i;
                const double d=sqrt(P[3*i+2]);
                y[p]+=u*w[p];
                y[p+1]+=u*(w[p+1]-d*t[k])+v*d;
            }
        }
    }
    return true;
}
#undef D5CM
