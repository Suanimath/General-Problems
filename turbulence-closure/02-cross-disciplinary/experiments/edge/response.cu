// Include after climate/cuda/operators.cu.
// No phase or padding convention changes. One warp-reduced block per track.
extern "C" __global__ void tuned_jh(int U,int N,double scale,const Z *w,
        const double *info,double *obs) {
    int b=blockIdx.x;
    double t[3]={};
    for(int j=threadIdx.x;j<U;j+=256) {
        double h=info[MULT*U+j]*norm2(w[b*U+j]),q=info[Q*U+j];
        t[0]+=h; t[1]+=h*q; t[2]+=h*q*q;
    }
    sum_block(t);
    if(!threadIdx.x) {
        double *o=obs+b*STRIDE;
        double K=.5*N,p=K*K*K;
        o[LAMBDA]=scale*sqrt(t[2])/(p*p*(1.-.95/log(K)));
        o[GAMMA]=t[0]>0.?.95*t[1]/t[0]:0.;
    }
}

// The dealiased bracket M J(Mw) gives e=z=0 identically, in exact arithmetic.
// EDGE contains phi, DAMP contains the same phi, PROFILE holds the optional T.
// Put T on the output in this same pass. No separate adjoint kernel for T.
extern "C" __global__ void boundary(
        int U,int P,int N,int atten,double nu,double tail,
        const Z *w,const double *info,const int *offset,Z *spectrum,double *obs) {
    int l=blockIdx.x;
    double t[4]={};
    for(int j=threadIdx.x;j<U;j+=256) {
        double h=info[MULT*U+j]*norm2(w[l*U+j]);
        double iq=info[IQ*U+j],d=info[DAMP*U+j];
        t[0]+=h; t[1]+=h*iq; t[2]+=d*h*iq; t[3]+=d*h;
        if(atten && offset[j]>=0) {
            int idx=l*P+offset[j];
            spectrum[idx]=times(spectrum[idx],info[PROFILE*U+j]);
        }
    }
    sum_block(t);
    if(threadIdx.x) return;
    double *o=obs+l*STRIDE;
    double m=t[0],u=t[1],a=t[2],b=t[3],K=.5*N;
    double lam=0.,gam=0.;
    if(m>0. && u>0.) {
        double S=sqrt(m),dz=tail*S*b,de=dz/(K*(K+sqrt(S/(PI*nu))));
        double det=u*b-m*a;
        double v=det>1.e-12*u*b?(u*dz-m*de)/det:0.;
        lam=fmin(2*S,fmax(0.,v));
        gam=fmin(2*S,fmin((lam*a-de)/u,(lam*b-dz)/m));
        if(lam!=v || gam==2*S) o[CAPPED]+=1.;
        o[GAP]=fmax(o[GAP],fmax((gam*u-lam*a+de)/(1.+de),
                                (gam*m-lam*b+dz)/(1.+dz)));
    }
    o[LAMBDA]=lam;
    o[GAMMA]=gam;
}
