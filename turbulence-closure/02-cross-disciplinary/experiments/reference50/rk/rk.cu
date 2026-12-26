// Full explicit right-hand side and four stages of classical RK4.
// The shared product kernel increments counters[0] at each RHS evaluation.
using Complex=double2;
using Counter=unsigned long long;
constexpr int N=1024, K=512, H=513, M=1536, R=769, U=N*H;

__device__ inline double maximum(double x) {
    #pragma unroll
    for (int d=16;d>0;d/=2)
        x=fmax(x,__shfl_down_sync(0xffffffff,x,d));
    return x;
}

extern "C" __global__ void stage(Complex* __restrict__ w, Complex* __restrict__ y,
                                 Complex* __restrict__ sum, const Complex* __restrict__ pad,
                                 Complex* __restrict__ budget, Counter *counters,
                                 double h, int s, int log) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    double mag=0.;
    if (i<U) {
        const int x=i%H, r=i/H, ky=(r<K?r:r-N), q=x*x+ky*ky;
        if (x==K || r==K || q==0) {
            w[i]={0.,0.}; y[i]={0.,0.}; sum[i]={0.,0.};
            if (log && s==0) {
                #pragma unroll
                for (int j=0;j<4;++j) budget[i+j*U]={0.,0.};
            }
        } else {
            const Complex base=w[i], state=(s==0?base:y[i]);
            const Complex unscaled=pad[(ky<0?M+ky:ky)*R+x];
            constexpr double scale=1./(M*M);
            const Complex a={scale*unscaled.x,scale*unscaled.y};
            const double loss=.1+q*(1./20000.);
            const Complex f={a.x-loss*state.x-(i==4?2.:0.), a.y-loss*state.y};
            const double weight=(s==1 || s==2)?2.:1.;
            const Complex old=(s==0?Complex{0.,0.}:sum[i]);
            const Complex total={old.x+weight*f.x,old.y+weight*f.y};
            if (log) {
                // Previous state, time-weighted stage state, weighted
                // nonlinear part, and instantaneous A(w[n]).
                if (s==0) {
                    budget[i]=base; budget[i+U]=state; budget[i+2*U]=a; budget[i+3*U]=a;
                } else {
                    const Complex avg=budget[i+U], adv=budget[i+2*U];
                    const double k=(s==3)?1./6.:1.;
                    budget[i+U]={k*(avg.x+weight*state.x),k*(avg.y+weight*state.y)};
                    budget[i+2*U]={k*(adv.x+weight*a.x),k*(adv.y+weight*a.y)};
                }
            }
            Complex next;
            if (s==3) {
                next={base.x+(h/6.)*total.x,base.y+(h/6.)*total.y};
                w[i]=next;
            } else {
                const double scale_h=(s==2?h:.5*h);
                next={base.x+scale_h*f.x,base.y+scale_h*f.y};
                sum[i]=total;
                y[i]=next;
            }
            mag=next.x*next.x+next.y*next.y;
            if (!(mag<=1.e8)) atomicMin(counters+1,counters[0]);
        }
    }
    __shared__ double partial[8];
    const int lane=threadIdx.x&31, warp=threadIdx.x>>5;
    mag=maximum(mag);
    if (!lane) partial[warp]=mag;
    __syncthreads();
    if (!warp) {
        mag=maximum(lane<8?partial[lane]:0.);
        if (!lane) atomicMax(counters+2,(Counter)__double_as_longlong(mag));
    }
}
