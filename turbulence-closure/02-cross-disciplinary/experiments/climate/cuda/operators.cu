// Double precision. Frame batches do not share reductions or histories.
// cuFFT is unnormalized in both directions. Divide each forward by M*M.
using Z=double2;
constexpr double PI=3.14159265358979323846;
enum {E0=0,Z0,OLD_U,OLD_M,NSTEP,FAILED,PEAK,PROJECTS,FACTOR,CAPPED,GAP,
      PHI,PSI,TAPER,EPS,MU,GAIN,LAMBDA,GAMMA,STRIDE=24};
enum {Q=0,IQ,FILTER,PROFILE,DAMP,EDGE,DECAY,MULT,WEIGHT};
enum {FAST=-3,STAGE=-4,BALANCE=-5,RING=-6,LEITH=4,JH=5,EXP=6};
__device__ inline Z mul(Z a,Z b) {return {a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x};}
__device__ inline Z conjz(Z a) {return {a.x,-a.y};}
__device__ inline Z times(Z a,double f) {return {a.x*f,a.y*f};}
__device__ inline Z rot(Z a,double f) {return {-a.y*f,a.x*f};}
__device__ inline Z add(Z a,Z b) {return {a.x+b.x,a.y+b.y};}
__device__ inline double norm2(Z a) {return a.x*a.x+a.y*a.y;}
__device__ inline double dot(Z a,Z b) {return a.x*b.x+a.y*b.y;}
__device__ inline bool raw(int m) {return m<1 || m>=4;}
__device__ inline bool oriented(int m) {return m==-2||m==FAST||m==STAGE||m==RING;}
__device__ inline double soft(double r) {r=fmin(1.,4096*r);return r*(2.-r);}

// 256 threads per block. Only thread 0 uses the result.
template<int L,bool MaxLast=false>
__device__ inline void sum_block(double (&a)[L]) {
    __shared__ double scratch[L][8];
    int t=threadIdx.x, lane=t%32, warp=t/32;
    #pragma unroll
    for(int j=0;j<L;++j) {
        #pragma unroll
        for(int d=16;d;d/=2) {
            double b=__shfl_down_sync(0xffffffff,a[j],d);
            a[j]=(MaxLast && j==L-1)?fmax(a[j],b):a[j]+b;
        }
        if(!lane) scratch[j][warp]=a[j];
    }
    __syncthreads();
    if(!warp) {
        #pragma unroll
        for(int j=0;j<L;++j) {
            a[j]=lane<8?scratch[j][lane]:0.;
            #pragma unroll
            for(int d=4;d;d/=2) {
                double b=__shfl_down_sync(0xffffffff,a[j],d);
                a[j]=(MaxLast && j==L-1)?fmax(a[j],b):a[j]+b;
            }
        }
    }
}

extern "C" __global__ void begin_state(
        int code,int U,const double *info,const Z *x,Z *w,Z *acc,double *obs) {
    int b=blockIdx.x, base=b*U;
    double a[4]={};
    for(int j=threadIdx.x;j<U;j+=256) {
        Z z=x[base+j];
        double p=norm2(z)*info[MULT*U+j];
        a[0]+=p*info[IQ*U+j]; a[1]+=p;
        if(raw(code)) z=times(z,1./info[FILTER*U+j]);
        w[base+j]=z; acc[base+j]={};
        p=norm2(z)*info[MULT*U+j];
        a[2]+=p*info[IQ*U+j]; a[3]+=p;
    }
    sum_block(a);
    if(!threadIdx.x) {
        double *d=obs+b*STRIDE;
        for(int j=0;j<STRIDE;++j) d[j]=j<4?a[j]:0.;
        d[FACTOR]=1.;
    }
}

extern "C" __global__ void analyze(
        int code,int N,int U,const Z *w,const double *info,double *obs) {
    int b=blockIdx.x,h=N/2,r=h+1;
    w+=b*U;
    double a[9]={};
    for(int j=threadIdx.x;j<U;j+=256) {
        int x=j%r, y=j/r;
        if(y>h) y-=N;
        int s=max(x,abs(y));
        Z z=w[j];
        double p=norm2(z)*info[MULT*U+j],q=info[Q*U+j];
        a[0]+=p;
        a[1]+=p*(q/(h*h))*sqrt(q/(h*h));
        if(code==-1 || code==-2) {
            double e=p*info[IQ*U+j];
            a[2]+=e*info[WEIGHT*U+j];
            if(s>=7*h/8 && s<h) a[3]+=e;
            if(s>=6*h/8 && s<7*h/8) a[4]+=e;
        }
        if(oriented(code)) {
            if(x>0) {
                Z v=mul(z,conjz(w[j-1]));
                a[5]+=2*v.x;
                a[6]+=2*v.y;
            }
            Z u=mul(z,conjz(w[j>=r?j-r:j+U-r]));
            a[7]+=info[MULT*U+j]*u.x;
            a[8]+=info[MULT*U+j]*u.y;
        }
    }
    sum_block(a);
    if(!threadIdx.x) {
        double *d=obs+b*STRIDE;
        d[EPS]=a[1]/16.;
        double u=a[2]>0.?a[3]/a[2]:0.;
        d[MU]=a[2]>0.?fmin(.75,1.75*u*u/fmax((a[4]-a[3])/a[2],1./64)):0.;
        d[PHI]=atan2(a[6],a[5]); d[PSI]=atan2(a[8],a[7]);
        d[TAPER]=oriented(code)?(a[0]>0.?soft(hypot(a[5],a[6])/a[0])*
                                       soft(hypot(a[7],a[8])/a[0]):0.):1.;
    }
}

extern "C" __global__ void gate_prep(
        int B,int code,int N,int U,int P,const int *idx,const double *op,
        const double *obs,const Z *w,Z *g,Z *phase) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*P) return;
    int b=i/P,h=i%P,j=idx[h];
    Z a={};
    if(j>=0) {
        a=w[b*U+j];
        if(oriented(code)) {
            int y=j/(N/2+1);
            if(y>N/2) y-=N;
            double v=obs[b*STRIDE+PHI]*(j%(N/2+1))+obs[b*STRIDE+PSI]*y;
            Z p;
            sincos(v,&p.y,&p.x);
            phase[b*U+j]=p;
            a=mul(a,conjz(p));
        }
    }
    g[2*b*P+h]=rot(a,op[h]);
    g[(2*b+1)*P+h]=rot(a,op[P+h]);
}

extern "C" __global__ void gate_weight(int R,double *obs,const double *v,double *out) {
    int b=blockIdx.x;
    v+=b*2*R; out+=b*2*R;
    double *d=obs+b*STRIDE,e=d[EPS],a[1]={};
    for(int j=threadIdx.x;j<R;j+=256) {
        double u=v[j],w=v[R+j];
        double c=e>0.?e/(e+u*u+w*w):0.;
        a[0]+=c*c;
        out[j]=c*u;
        out[j+R]=c*w;
    }
    sum_block(a);
    if(!threadIdx.x) d[GAIN]=(a[0]>0.?1.5*d[TAPER]/a[0]:0.);
}

// Pack all real harmonic components for one batched inverse plan.
extern "C" __global__ void base_prep(int B,int U,int P,int F,const int *idx,
        const Z *features,const Z *w,Z *out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*F*P) return;
    int b=i/(F*P),p=i%P,j=idx[p];
    out[i]=j>=0?mul(features[i%(F*P)],w[b*U+j]):Z{};
}

// The frozen ring stays in the same canonical coordinates at each stage.
extern "C" __global__ void combined_prep(
        int B,int code,int U,int P,int F,const int *idx,const Z *features,
        const double *op,const double *obs,const Z *w,const Z *phase,
        const Z *gate,Z *out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*P) return;
    int b=i/P,p=i%P,j=idx[p];
    Z s={};
    if(j>=0) {
        s=w[b*U+j];
        if(oriented(code)) s=mul(s,conjz(phase[b*U+j]));
    } else if(op[2*P+p]!=0. || op[3*P+p]!=0.) {
        Z v=add(times(gate[2*b*P+p],op[2*P+p]),times(gate[(2*b+1)*P+p],op[3*P+p]));
        s=rot(v,obs[b*STRIDE+GAIN]);
    }
    #pragma unroll
    for(int k=0;k<4;++k) out[(F*b+k)*P+p]=mul(s,features[k*P+p]);
    if(F==6) {
        out[(F*b+4)*P+p]=j>=0?mul(s,features[4*P+p]):Z{};
        out[(F*b+5)*P+p]=j>=0?mul(s,features[5*P+p]):Z{};
    }
}

extern "C" __global__ void contract(
        int B,int N,int R,int F,const double *v,const double *gate,const double *obs,double *out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*R) return;
    int b=i/R,p=i%R;
    v+=b*F*R+p;
    double a=v[0]*v[3*R]-v[R]*v[2*R];
    if(F==6) {
        gate+=b*2*R+p;
        a+=(2./N)*obs[b*STRIDE+MU]*(gate[0]*v[5*R]-gate[R]*v[4*R]);
    } else if(F>=14) {
        a+=v[2*R]*v[5*R]-v[3*R]*v[4*R];
        for(int j=6;j<F;j+=4) a+=v[j*R]*v[(j+3)*R]-v[(j+1)*R]*v[(j+2)*R];
    }
    out[i]=a;
}

__device__ inline Z crop(int code,int j,int i,int b,int P,int R,
        const int *offset,const Z *spectrum,const Z *phase) {
    int off=offset[j];
    if(off<0 || !j) return {};
    Z p=times(spectrum[b*P+off],1./R);
    return oriented(code)?mul(p,phase[i]):p;
}

// Compute one pair of global coefficients for each member and stage.
extern "C" __global__ void coefficients(
        int code,int N,int U,int P,int R,double nu,double tail,
        const Z *w,const double *info,const int *offset,const Z *spectrum,
        const Z *phase,double *obs) {
    int l=blockIdx.x;
    double t[7]={};
    bool ring=(code==-1||code==-2||code==RING);
    for(int j=threadIdx.x;j<U;j+=256) {
        int i=l*U+j;
        Z x=w[i];
        double v=info[MULT*U+j],q=info[Q*U+j],iq=info[IQ*U+j];
        double h=v*norm2(x);
        t[0]+=h;
        if(code==LEITH || code==JH) {
            t[1]+=h*q;
            t[2]+=h*q*q;
        } else {
            Z p=crop(code,j,i,l,P,R,offset,spectrum,phase);
            double z=v*dot(p,x),d=ring?q*info[PROFILE*U+j]:info[DAMP*U+j];
            t[1]+=h*iq;
            t[2]+=d*h*iq;
            t[3]+=d*h;
            t[4]+=z*iq;
            t[5]+=z;
            t[6]+=h*info[EDGE*U+j];
        }
    }
    sum_block(t);
    if(threadIdx.x) return;
    double *s=obs+l*STRIDE;
    double m=t[0],u=t[1],a=t[2],b=t[3],e=t[4],z=t[5],K=.5*N;
    double lambda=0.,gamma=0.;
    if(code==LEITH) {
        lambda=sqrt(u)/(2.*sqrt(2.)*K*K*K);
    } else if(code==JH) {
        double p=K*K*K;
        lambda=sqrt(a)/(p*p*(1.-.95/log(K)));
        gamma=m>0.?.95*u/m:0.;
    } else if(ring) {
        double L=4*K*K;
        if(b>0.) lambda=fmax(0.,fmax(z/b,(L*e-z)/(L*a-b)));
    } else if(m>0. && u>0.) {
        double S=sqrt(m),dz=fmax(0.,-z)+tail*S*t[6],de=dz/(K*(K+sqrt(S/(PI*nu))));
        double det=u*b-m*a;
        double v=det>1.e-12*u*b?(u*(z+dz)-m*(e+de))/det:0.;
        lambda=fmin(2*S,fmax(0.,v));
        gamma=fmin(2*S,fmin((lambda*a-e-de)/u,(lambda*b-z-dz)/m));
        if(lambda!=v || gamma==2*S) s[CAPPED]+=1.;
        s[GAP]=fmax(s[GAP],fmax((e-lambda*a+gamma*u+de)/(1.+fabs(e)+de),
                                (z-lambda*b+gamma*m+dz)/(1.+fabs(z)+dz)));
    }
    s[LAMBDA]=lambda;
    s[GAMMA]=gamma;
}

extern "C" __global__ void update(
        int B,int code,int stage,int U,int P,int R,double beta,
        const int *offset,const Z *spectrum,const Z *phase,const double *info,
        const double *obs,const double *linear,const double *addend,const double *force,
        Z *w,Z *acc,Z *probe) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*U) return;
    int j=i%U,b=i/U;
    Z p=crop(code,j,i,b,P,R,offset,spectrum,phase);
    double lambda=obs[b*STRIDE+LAMBDA],gamma=obs[b*STRIDE+GAMMA];
    double q=info[Q*U+j],s=0.;
    if(code==LEITH) s=-lambda*q;
    else if(code==JH) s=lambda*q*(gamma-q);
    else if(code==-1||code==-2||code==RING) s=-lambda*q*info[PROFILE*U+j];
    else if(code==FAST||code==STAGE||code==BALANCE) s=gamma-lambda*info[DAMP*U+j];
    Z y=add(p,times(w[i],s));
    if(stage<0) {
        probe[i]=raw(code)?times(y,info[FILTER*U+j]):y;
        return;
    }
    Z f=add(y,times(acc[i],beta));
    f.x+=force[j];
    acc[i]=f;
    w[i]=add(times(w[i],linear[stage*U+j]),times(f,addend[stage*U+j]));
}

// Failure is sticky. A failed member is zeroed and never re-enters scoring.
extern "C" __global__ void finish(
        int code,int U,int k,double fade,double load,const double *info,Z *w,double *obs) {
    int b=blockIdx.x;
    w+=b*U;
    double *s=obs+b*STRIDE;
    bool limited=code<=FAST;
    __shared__ double r;
    double a[5]={};
    for(int j=threadIdx.x;j<U;j+=256) {
        double v=norm2(w[j]);
        if(raw(code)) v*=info[FILTER*U+j]*info[FILTER*U+j];
        a[4]=isfinite(v)?fmax(v,a[4]):1.e120;
        if(code==EXP) {
            double f=info[DECAY*U+j];
            w[j]=times(w[j],f);
            v*=f*f;
        }
        v*=info[MULT*U+j];
        a[0]+=v*info[IQ*U+j]; a[1]+=v;
        if(limited) {
            double p=norm2(w[j])*info[MULT*U+j];
            a[2]+=p*info[IQ*U+j]; a[3]+=p;
        }
    }
    sum_block<5,true>(a);
    if(!threadIdx.x) {
        r=1.;
        if(s[FAILED]==0.) {
            int t=(int)s[NSTEP]+1;
            s[NSTEP]=t;
            s[PEAK]=fmax(s[PEAK],sqrt(a[4]));
            if(!(a[4]<=1.e8)) s[FAILED]=t;
            if(limited && !s[FAILED]) {
                double e=fade*sqrt(s[OLD_U])+.25*load;
                double z=fade*sqrt(s[OLD_M])+load;
                if(a[2]>e*e) r=fmin(r,e/sqrt(a[2]));
                if(a[3]>z*z) r=fmin(r,z/sqrt(a[3]));
                if(r<1.) {
                    s[PROJECTS]+=1.;
                    s[FACTOR]=fmin(s[FACTOR],r);
                }
                s[OLD_U]=r*r*a[2];
                s[OLD_M]=r*r*a[3];
            }
            if(!(t%k) && (r*r*a[0]>100*s[E0] || r*r*a[1]>100*s[Z0])) s[FAILED]=t;
        }
        if(s[FAILED]!=0.) r=0.;
    }
    __syncthreads();
    if(r<1.) for(int j=threadIdx.x;j<U;j+=256)
        w[j]=r>0.?times(w[j],r):Z{};
}

extern "C" __global__ void sample_state(
        int B,int code,int U,int slot,const double *info,const Z *w,Z *out) {
    int j=blockDim.x*blockIdx.x+threadIdx.x;
    if(j<B*U) out[slot*B*U+j]=raw(code)?times(w[j],info[FILTER*U+(j%U)]):w[j];
}
