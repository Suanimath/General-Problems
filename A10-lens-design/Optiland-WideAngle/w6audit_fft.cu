// Optional independent 4N-padded complex FP64 cuFFT check. The pupil is
// translated to the top left; this changes the FFT phase but not its intensity.
extern "C" __global__ void fill_padded(const Pixel* p,double2* f,long long N){
    int i=blockIdx.x*W+threadIdx.x,n=N/4,x=i%N,y=i/N;
    double2 u={0.,0.};
    if(y<n&&x<n){
        Pixel a=p[y*n+x];
        u.x=a.amp*cos(a.phase);u.y=a.amp*sin(a.phase);
    }
    f[i]=u;
}
extern "C" __global__ void psf(double2* f) {
    int i=blockIdx.x*W+threadIdx.x;
    double2 a=f[i];f[i]={a.x*a.x+a.y*a.y,0.};
}
// Recompute frequency, registration and OTF components from FFT samples.
// No direct-overlap output enters those components. The count and
// amplitude-only envelope are copied metadata.
extern "C" __global__ void sample_fft(const Data* d,const double2* f,const double* q,
                                       double* a,long long k,long long N) {
    int j=threadIdx.x;
    if(j>=2)return;
    const Ref& r=d->ref[k];
    const Ref& ref=d->ref[k-k%3+1];
    int base=24+8*(k*2+j);
    const double* z=q+base;
    double* p=a+base;
    double step=fabs(r.width[j])/(wl(k%3)*(N/4-1));
    double h=20./step;
    int lag=(h>0 && h<N/2-1)?(int)h:0;
    double t=h-lag;
    int stride=j?1:N;
    double2 b=f[lag*stride],c=f[(lag+1)*stride];
    double x=(b.x+t*(c.x-b.x))/f[0].x;
    double y=(b.y+t*(c.y-b.y))/f[0].x*r.sign[j];
    double v=j?r.center.x:r.center.y;
    double phi=2.*PI*20.*(v-(j?ref.center.x:ref.center.y));
    p[0]=cos(phi)*x+sin(phi)*y;
    p[1]=cos(phi)*y-sin(phi)*x;
    p[2]=hypot(x,y);p[3]=z[3];p[4]=r.width[j];p[5]=h;p[6]=v;p[7]=z[7];
    if(!j) a[12+k]=f[0].x/(N*N*z[7]);
}
extern "C" __global__ void check_fft(Data* d,const double* q,const double* a,double* report){
    if(threadIdx.x)return;
    double otf=0,mtf=0,trans=0;
    bool good=true;
    for(int j=0;j<24;j++){
        int i=24+8*j;
        double delta=hypot(q[i]-a[i],q[i+1]-a[i+1]);
        otf=fmax(otf,delta);
        good=good && delta<1.e-11;
    }
    for(int j=1;j<=8;j++){
        mtf=fmax(mtf,fabs(q[j]-a[j]));
        good=good && fabs(q[j]-a[j])<1.e-11;
    }
    for(int j=12;j<24;j++){
        trans=fmax(trans,fabs(q[j]-a[j]));
        good=good && fabs(q[j]-a[j])<1.e-11;
    }
    report[0]=a[0]; report[1]=a[0]-q[0]; report[2]=otf; report[3]=mtf; report[4]=trans;
    report[5]=good;
    if(!good)d->bad=1;
}
