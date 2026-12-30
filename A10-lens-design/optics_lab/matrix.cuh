// Row-major ray matrices on (height, reduced angle). All lengths in mm.
struct Mat { double a,b,c,d; };
__device__ inline Mat eye() { return {1.,0.,0.,1.}; }
__device__ inline Mat travel(double h) { return {1.,h,0.,1.}; }
__device__ inline Mat power(double p) { return {1.,0.,-p,1.}; }
__device__ inline Mat step(double c,double t,double n,double m) {
    double p=c*(m-n), h=t/m;
    return {1.-p*h,h,-p,1.};
}
__device__ inline Mat operator*(Mat l,Mat r) {
    return {l.a*r.a+l.b*r.c,l.a*r.b+l.b*r.d,
            l.c*r.a+l.d*r.c,l.c*r.b+l.d*r.d};
}
__device__ inline bool finite4(Mat v) {
    return isfinite(v.a)&&isfinite(v.b)&&isfinite(v.c)&&isfinite(v.d);
}
__device__ inline double nd(const double *rows,int i,int w) {
    return i<0?1.:rows[6*i+3+w];
}
extern "C" __global__ void cuts(const double* rows,int n,Mat* pre,Mat* post,Mat* check) {
    int w=threadIdx.x;
    if(w>=3)return;
    Mat m=eye(),r=eye();
    pre[w]=m;
    for(int j=0;j<n;j++) {
        const double* s=rows+6*j;
        double p=(s[3+w]-nd(rows,j-1,w))*s[0];
        m=step(s[0],s[1],nd(rows,j-1,w),s[3+w])*m;
        pre[3*(j+1)+w]=m;
        // Reconstruct directly from two ray trajectories, without the Mat step.
        r.c-=p*r.a; r.d-=p*r.b;
        r.a+=s[1]*r.c/s[3+w]; r.b+=s[1]*r.d/s[3+w];
    }
    check[w]=r;
    m=eye();
    post[3*n+w]=m;
    for(int j=n-1;j>=0;j--) {
        const double* s=rows+6*j;
        m=m*step(s[0],s[1],nd(rows,j-1,w),s[3+w]);
        post[3*j+w]=m;
    }
}
