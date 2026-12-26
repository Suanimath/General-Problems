// Complex spectra are normalized by N^2. cuFFT transforms are unnormalized.
// Both coordinates use strict |k| < N/2, including in the enlarged transform.
using Z = double2;
using Index = unsigned long long;

constexpr int N=1024, K=N/2, H=K+1, M=1536, R=M/2+1;
constexpr int U=N*H, P=M*R, A=M*M;
constexpr double DT=.000125, ALPHA=.1, NU=1./20000., SCALE=1./A;

__device__ inline Z deriv(Z w, double k) {return {-k*w.y, k*w.x};}

extern "C" __global__ void lift(const Z *__restrict__ w, const double *__restrict__ iq,
                                 Z *__restrict__ z) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if (j>=P) return;
    const int x=j%R, row=j/R, y=(row<M/2?row:row-M);
    Z wx={0.,0.}, wy=wx, px=wx, py=wx;
    if (x<K && y>-K && y<K) {
        const int i=(y<0?N+y:y)*H+x;
        const Z a=w[i];
        const double inv=iq[i];
        px=deriv(a,x*inv); wy=deriv(a,y);
        py=deriv(a,y*inv); wx=deriv(a,x);
    }
    // Entire padding is rewritten. Z2D may destroy its input.
    z[j]=px; z[P+j]=wy; z[2*P+j]=py; z[3*P+j]=wx;
}

extern "C" __global__ void product(Z *f, Index *monitor) {
    const int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=A/2) return;
    if(!j) ++monitor[0];
    // Each double2 holds two adjacent *real* mesh samples.
    const Z a=f[j], b=f[A/2+j], c=f[A+j], d=f[3*A/2+j];
    f[j]={a.x*b.x-c.x*d.x, a.y*b.y-c.y*d.y};
}

__device__ inline double warp_max(double m) {
    #pragma unroll
    for(int d=16; d; d/=2)
        m=fmax(m,__shfl_down_sync(0xffffffff,m,d));
    return m;
}

extern "C" __global__ void take_step(const Z *__restrict__ w, const Z *__restrict__ prev,
                                     const Z *__restrict__ pad, Z *__restrict__ out,
                                     Z *__restrict__ current, Index *monitor) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    const Index step=monitor[0];
    double mag=0.;
    if(i<U) {
        const int x=i%H, r=i/H, y=(r<K?r:r-N), q=x*x+y*y;
        if (x==K || r==K || q==0) {
            current[i]={0.,0.};
            out[i]={0.,0.};
        } else {
            const Z f=pad[(y<0?M+y:y)*R+x], a={f.x*SCALE,f.y*SCALE};
            const Z v=w[i], old=prev[i];
            const double right=1.-.5*DT*NU*q;
            const double left=1.+DT*(ALPHA+.5*NU*q);
            const double fx=(i==4 ? -2. : 0.);
            const double ax=(step==1?a.x:1.5*a.x-.5*old.x);
            const double ay=(step==1?a.y:1.5*a.y-.5*old.y);
            const Z next={(right*v.x+DT*(ax+fx))/left, (right*v.y+DT*ay)/left};
            current[i]=a;
            out[i]=next;
            mag=next.x*next.x+next.y*next.y;
            if (!(mag<=1.e8)) atomicMin(monitor+1,step);
        }
    }
    // Track the spectral peak on all steps. No host synchronization needed.
    __shared__ double partial[8];
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    mag=warp_max(mag);
    if (!lane) partial[warp]=mag;
    __syncthreads();
    if (!warp) {
        mag=warp_max(lane<8?partial[lane]:0.);
        if (!lane) atomicMax(monitor+2,(Index)__double_as_longlong(mag));
    }
}
