// Additional controls. Included after the common operators in operators.cu.
// For models stepping filtered coefficients, express the control bounds
// in the same visible, unfiltered coordinates as the new closures.
extern "C" __global__ void raw_start(int U,const double *info,const Z *w,double *obs) {
    int b=blockIdx.x;
    double h[2]={};
    for(int j=threadIdx.x;j<U;j+=256) {
        double g=info[FILTER*U+j],v=norm2(w[b*U+j])*info[MULT*U+j]/(g*g);
        h[0]+=v*info[IQ*U+j]; h[1]+=v;
    }
    sum_block(h);
    if(threadIdx.x==0) {
        obs[b*STRIDE+OLD_U]=h[0];
        obs[b*STRIDE+OLD_M]=h[1];
    }
}

// Capacity along the backward-Euler hyperviscosity family. Damping is
// increasing with |k|, phase preserving, and triggered only on excess.
// Every thread in the block must follow every reduction.
extern "C" __global__ void check_step(
        int code,int U,int k,double fade,double load,const double *info,
        Z *w,double *obs,int selective) {
    int b=blockIdx.x;
    w+=b*U;
    double *s=obs+b*STRIDE;
    __shared__ double z[12];
    double a[5]={};
    for (int j=threadIdx.x;j<U;j+=256) {
        double g=info[FILTER*U+j],v=norm2(w[j]);
        double vf=raw(code)?v*(g*g):v;
        double vr=raw(code)?v:v/(g*g);
        a[4]=isfinite(vf)?fmax(a[4],vf):1.e120;
        double mult=info[MULT*U+j],iq=info[IQ*U+j];
        a[0]+=mult*vf*iq;
        a[1]+=mult*vf;
        a[2]+=mult*vr*iq;
        a[3]+=mult*vr;
    }
    sum_block<5,true>(a);
    if(!threadIdx.x) {
        double e=fade*sqrt(s[OLD_U])+.25*load;
        double m=fade*sqrt(s[OLD_M])+load;
        z[0]=e*e; z[1]=m*m;
        z[2]=1.;
        z[3]=0.;
        int t=(int)s[NSTEP]+1;
        if(!s[FAILED]) {
            s[NSTEP]=t;
            s[PEAK]=fmax(s[PEAK],sqrt(a[4]));
            if(!(a[4]<=1.e8)) s[FAILED]=t;
        }
        if(s[FAILED]) z[2]=0.;
        else if(a[2]>z[0] || a[3]>z[1]) {
            double f=1.;
            if(a[2]>e*e) f=fmin(f,e/sqrt(a[2]));
            if(a[3]>m*m) f=fmin(f,m/sqrt(a[3]));
            s[PROJECTS]+=1.;
            if(!selective) z[2]=f;
            else {
                z[3]=1.;
                // d=(q/K^2)^3. q>=1 => d>=1/K^6 on nonzero modes.
                // Compare in log(1+theta) to resolve mild damping at small h.
                z[4]=0.;
                z[5]=log1p((1./f-1.)/info[DAMP*U+1])+1.e-12;
            }
        }
        z[6]=a[0]; z[7]=a[1]; z[8]=a[2]; z[9]=a[3];
    }
    __syncthreads();
    if(z[3]>0.) {
        for(int j=0;j<=16;++j) {
            if(threadIdx.x==0)
                z[10]=expm1(j==16?z[5]:.5*(z[4]+z[5]));
            __syncthreads();
            double p[4]={};
            for(int i=threadIdx.x;i<U;i+=256) {
                double d=info[DAMP*U+i];
                double f=1./(1.+z[10]*d);
                double g=info[FILTER*U+i],v=norm2(w[i])*info[MULT*U+i]*f*f;
                double vr=raw(code)?v:v/(g*g),vf=raw(code)?v*g*g:v;
                double iq=info[IQ*U+i];
                p[0]+=vr*iq; p[1]+=vr;
                if(j==16) { p[2]+=vf*iq; p[3]+=vf; }
            }
            sum_block(p);
            if(threadIdx.x==0) {
                if(j==16) {
                    z[6]=p[2]; z[7]=p[3]; z[8]=p[0]; z[9]=p[1];
                    s[FACTOR]=fmin(s[FACTOR],1./(1.+z[10]*8.));
                    double err=fmax(p[0]/z[0],p[1]/z[1])-1.;
                    s[20]=fmax(s[20],err);
                } else if(p[0]<=z[0] && p[1]<=z[1]) z[5]=.5*(z[4]+z[5]);
                else z[4]=.5*(z[4]+z[5]);
            }
            __syncthreads();
        }
    }
    if(!threadIdx.x && !s[FAILED]) {
        double f=z[2];
        s[OLD_U]=f*f*z[8]; s[OLD_M]=f*f*z[9];
        s[FACTOR]=fmin(s[FACTOR],f);
        if(!((int)s[NSTEP]%k) && (f*f*z[6]>100*s[E0] || f*f*z[7]>100*s[Z0])) {
            s[FAILED]=s[NSTEP];
            z[2]=0.;
        }
    }
    __syncthreads();
    if(z[2]<1. || z[3]>0.) {
        for(int i=threadIdx.x;i<U;i+=256) {
            double f=z[3]>0.?z[2]/(1.+z[10]*info[DAMP*U+i]):z[2];
            w[i]=f>0.?times(w[i],f):Z{};
        }
    }
}
