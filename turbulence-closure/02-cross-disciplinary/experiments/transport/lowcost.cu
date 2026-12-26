// Included after ../climate/cuda/operators.cu. The V arrays carry transposed
// histories. In this file only step-advance kernels can write them.
enum Coeff {TR_E=0,TR_R,TR_F,TR_J,TR_ADD,TR_CLOCK,TR_WEIGHT};
__device__ inline Z plus_real(Z u,double f){return {u.x+f,u.y};}
__device__ inline Z axpy(Z u,double a,Z v){return {a*u.x+v.x,a*u.y+v.y};}

extern "C" __global__ void clock_begin(int U,const double *info,const double *coeff,
                            const Z *w,double *obs){
    int b=blockIdx.x;
    double x[2]={};
    for(int j=threadIdx.x;j<U;j+=256){
        double z=norm2(w[b*U+j])*info[MULT*U+j]*coeff[TR_WEIGHT*U+j];
        x[0]+=z*info[IQ*U+j];
        x[1]+=z;
    }
    sum_block(x);
    if(!threadIdx.x){
        double *o=obs+b*STRIDE;
        o[OLD_U]=x[0];o[OLD_M]=x[1];
    }
}

// All linear terms, including the time-independent part of the JH split,
// are included exactly through the exponential and forcing increment.
// advance_coeffs is generated for the chosen four-step formula.
extern "C" __global__ void clock_step(int B,int U,int P,int R,int code,int stage,
       double h,const int *offset,const Z *spectrum,const Z *phase,const double *info,
       const double *coeff,const double *obs,const Z *state,Z *w,Z *V,
       Z *tmp,Z *first,Z *total){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B*U)return;
    int j=i%U,b=i/U;
    if(!j || offset[j]<0){tmp[i]={};w[i]={};return;}
    if(obs[b*STRIDE+FAILED]){
        tmp[i]={};w[i]={};
        return;
    }
    Z a=w[i];
    Z v=times(crop(code,j,i,b,P,R,offset,spectrum,phase),coeff[TR_J*U+j]);
    if(code==JH){
        double q=info[Q*U+j];
        const double *o=obs+b*STRIDE;
        double delta=coeff[TR_ADD*U+j]+q*o[LAMBDA]*(o[GAMMA]-q);
        v=axpy(state[i],coeff[TR_CLOCK*U+j]*delta,v);
    }
    double E=coeff[TR_E*U+j];
    double f=coeff[TR_F*U+j];
    Z d;
    if(stage<0){
        d=times(axpy(v,B0*h,V[i]),E);
    }else if(stage<2){
        double r=coeff[TR_R*U+j];
        if(stage==0){
            first[i]=v;
            total[i]=times(v,E);
        }else total[i]=axpy(v,2.*r,total[i]);
        tmp[i]=axpy(v,.5*h*(stage==0?r:1.),plus_real(times(a,r),f/(1.+r)));
        return;
    }else if(stage==2){
        double r=coeff[TR_R*U+j];
        total[i]=axpy(v,2.*r,total[i]);
        tmp[i]=axpy(v,h*r,plus_real(times(a,E),f));
        return;
    }else{
        d=times(add(total[i],v),h/6.);
        v=first[i];
    }
    int n=U*B;
    V[i]=axpy(d,C1,times(axpy(v,B1*h,V[i+n]),E));
    V[i+n]=axpy(d,C2,times(axpy(v,B2*h,V[i+2*n]),E));
    V[i+2*n]=axpy(d,C3,times(v,B3*h*E));
    w[i]=add(plus_real(times(a,E),f),d);
}

// Check the candidate in the original filtered units before any repair.
// Quantify every proposed contraction even in the unprotected ablation.
// At a projection the increments in the digital filter must be corrected too.
extern "C" __global__ void clock_finish(int B,int code,int U,int k,int protect,
        double fade,double load,const double *info,const double *co,Z *w,Z *V,double *obs){
    int b=blockIdx.x;
    double *s=obs+b*STRIDE;
    __shared__ double r;
    double a[5]={};
    for(int j=threadIdx.x;j<U;j+=256){
        double bare=norm2(w[b*U+j]);
        double value=raw(code)?bare*info[FILTER*U+j]*info[FILTER*U+j]:bare;
        a[4]=isfinite(value)?fmax(value,a[4]):1.e120;
        double h=value*info[MULT*U+j];
        double u=bare*info[MULT*U+j]*co[TR_WEIGHT*U+j];
        a[0]+=h*info[IQ*U+j];a[1]+=h;
        a[2]+=u*info[IQ*U+j];a[3]+=u;
    }
    sum_block<5,true>(a);
    if(!threadIdx.x){
        r=1.;
        if(!s[FAILED]){
            int t=(int)s[NSTEP]+1;s[NSTEP]=t;
            s[PEAK]=fmax(s[PEAK],sqrt(a[4]));
            if(!(a[4]<=1.e8) || !isfinite(a[2]+a[3]))s[FAILED]=t;
            if(!s[FAILED]){
                double e=fade*sqrt(s[OLD_U])+.25*load;
                double z=fade*sqrt(s[OLD_M])+load;
                if(a[2]>e*e)r=fmin(r,e/sqrt(a[2]));
                if(a[3]>z*z)r=fmin(r,z/sqrt(a[3]));
                if(r<1.){
                    s[19]+=1.;s[20]=fmax(s[20],1.-r);
                    if(protect){
                        s[PROJECTS]+=1.;s[FACTOR]=fmin(s[FACTOR],r);
                    }else r=1.;
                }
                s[OLD_U]=r*r*a[2];s[OLD_M]=r*r*a[3];
                if(!(t%k) && (r*r*a[0]>100*s[E0] || r*r*a[1]>100*s[Z0]))s[FAILED]=t;
            }
        }
        if(s[FAILED])r=0.;
    }
    __syncthreads();
    if(r<1.){
        int n=B*U;
        for(int j=threadIdx.x;j<U;j+=256){
            int i=b*U+j;
            if(r>0.){
                Z v=times(w[i],r-1.);
                V[i]=axpy(v,C1,V[i]);V[i+n]=axpy(v,C2,V[i+n]);
                V[i+2*n]=axpy(v,C3,V[i+2*n]);
                w[i]=times(w[i],r);
            }else{
                w[i]={};
                V[i]={};V[i+n]={};V[i+2*n]={};
            }
        }
    }
}
