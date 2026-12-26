// Included after the first campaign's operators.cu and envelope.cu.
// A single (batch,mode) diagonal weight is applied on both sides of J.
extern "C" __global__ void screen(
        int B,int U,double dt,double reach,int law,const double *info,
        const Z *w,const double *obs,Z *scaled,double2 *coef) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B*U) return;
    int b=i/U,j=i%U;
    double s2=.5*dt*dt*info[Q*U+j]*obs[b*STRIDE+OLD_U];
    double r=sqrt(s2*(reach*reach/.85));
    double m=law==1?exp(-.5*s2):1.;
    if(r*m>1.) m=1./r;
    double z=fmin(1.,r*m);
    double2 h={sqrt(m),1./(1.+sqrt(fmax(0.,1.-z*z)))};
    scaled[i]=times(w[i],h.x);
    coef[i]=h;
}

extern "C" __global__ void adjoint(
        int B,int U,int P,const int *offset,const double2 *coef,Z *spectrum) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B*U) return;
    int j=offset[i%U];
    if(j>=0) {
        int p=(i/U)*P+j;
        spectrum[p]=times(spectrum[p],coef[i].x);
    }
}

// Diagonal negative closure frequencies can join linear CN dissipation.
extern "C" __global__ void march(
        int B,int code,int stage,int U,int P,int R,double dt,double delta,double nu,
        int semi,int law,int restart,const int *offset,const Z *spectrum,const Z *phase,
        const double *info,const double *obs,const double *force,
        Z *w,Z *acc,Z *probe,const double2 *coef) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B*U) return;
    int j=i%U,b=i/U;
    Z p=crop(code,j,i,b,P,R,offset,spectrum,phase);
    const double *o=obs+b*STRIDE;
    double lambda=o[LAMBDA],gamma=o[GAMMA];
    double q=info[Q*U+j],l=0.;
    if(code==LEITH) l=-lambda*q;
    else if(code==JH) l=lambda*q*(gamma-q);
    else if(code==FAST || code==BALANCE) l=gamma-lambda*info[DAMP*U+j];
    Z u=w[i];
    if(stage<0) {
        Z v=add(p,times(u,l));
        probe[i]=raw(code)?times(v,info[FILTER*U+j]):v;
        return;
    }
    double loss=semi?fmax(-l,0.):0.;
    Z rhs=add(p,times(u,l+loss));
    rhs.x+=force[j];
    bool first=o[NSTEP]==0. || o[NSTEP]==restart;
    Z x=first?u:acc[i];
    double h=first?.5*dt:dt,r=h*(nu*q+.1+loss);
    Z y=times(add(times(x,1.-r),times(rhs,2*h)),1./(1.+r));
    if(first) { acc[i]=u; w[i]=y; return; }
    double alpha=law?coef[i].y:1./(1.+sqrt(fmax(0.,1.-16.*dt*dt*q)));
    Z d=times(add(add(x,y),times(u,-2.)),.5*delta);
    acc[i]=add(u,times(d,alpha));
    w[i]=add(y,times(d,alpha-1.));
}


// Always retain the *unfiltered* energy for the next mode multiplier.
// Slots 19 and 20 give count and maximum size of hypothetical interventions.
// PROJECTS and FACTOR refer only to actually applied contractions.
extern "C" __global__ void watch(
        int code,int U,int k,double fade,double load,const double *info,
        Z *w,double *obs,int protect) {
    int b=blockIdx.x;
    w+=b*U;
    double *s=obs+b*STRIDE;
    double a[5]={};
    __shared__ double gain;
    for(int j=threadIdx.x;j<U;j+=256) {
        double g=info[FILTER*U+j],v=norm2(w[j]);
        double f=raw(code)?v*(g*g):v;
        double u=raw(code)?v:v/(g*g);
        double mult=info[MULT*U+j],iq=info[IQ*U+j];
        a[0]+=mult*f*iq;
        a[1]+=mult*f;
        a[2]+=mult*u*iq;
        a[3]+=mult*u;
        a[4]=isfinite(f)?fmax(a[4],f):1.e120;
    }
    sum_block<5,true>(a);
    if(!threadIdx.x) {
        gain=1.;
        if(!s[FAILED]) {
            int step=(int)s[NSTEP]+1;
            s[NSTEP]=step;
            s[PEAK]=fmax(s[PEAK],sqrt(a[4]));
            if(!(a[4]<=1.e8)) s[FAILED]=step;
            else {
                double e=fade*sqrt(s[OLD_U])+.25*load;
                double z=fade*sqrt(s[OLD_M])+load;
                double rho=1.;
                if(a[2]>e*e) rho=fmin(rho,e/sqrt(a[2]));
                if(a[3]>z*z) rho=fmin(rho,z/sqrt(a[3]));
                if(rho<1.) {
                    s[19]+=1.;
                    s[20]=fmax(s[20],1.-rho);
                    if(protect) {
                        gain=rho;
                        s[PROJECTS]+=1.;
                        s[FACTOR]=fmin(s[FACTOR],rho);
                    }
                }
                s[OLD_U]=gain*gain*a[2];
                s[OLD_M]=gain*gain*a[3];
                if(!(step%k) && (gain*gain*a[0]>100*s[E0] || gain*gain*a[1]>100*s[Z0]))
                    s[FAILED]=step;
            }
        }
        if(s[FAILED]) gain=0.;
    }
    __syncthreads();
    if(gain<1.) for(int j=threadIdx.x;j<U;j+=256)
        w[j]=gain>0.?times(w[j],gain):Z{};
}
