// The two levels of each field share cuFFT plans but have independent outputs.
// No trajectory shares a dot product with another member of the batch.
using Z = double2;
enum { FAILED=5, B_SV=17, A_NGM=18, ZERO_M=19, ZERO_H=20, NEG_B=21,
       NEG_A=22, STRIDE=24 };
__device__ inline Z add(Z a, Z b) { return {a.x+b.x,a.y+b.y}; }
__device__ inline Z scale(Z a, double s) { return {s*a.x,s*a.y}; }
__device__ inline double dot(Z a, Z b) { return a.x*b.x+a.y*b.y; }

extern "C" __global__ void dyn_products(
        int B, int R, int nf, int nc, const double *v, double *out) {
    int i = blockDim.x*blockIdx.x + threadIdx.x;
    if(i >= 2*B*R) return;
    int level=i/R, j=i%R;
    v += level*nf*R+j;
    out += level*nc*R+j;
    // The first four harmonic channels are psi_x, psi_y, w_x, w_y,
    // where -laplacian(psi) = w. This advection A is minus the paper's J.
    double wx=v[2*R], wy=v[3*R], g=sqrt(wx*wx+wy*wy);
    out[0] = v[0]*wy-v[R]*wx;
    out[R] = g*wx;
    out[2*R] = g*wy;
    if(nc==4) {
        // Isolate the NGM4 SGS term. Its advection already lives in out[0].
        out[3*R] = wx*v[5*R] - wy*v[4*R]
                 + v[6*R]*v[9*R] - v[7*R]*v[8*R]
                 + v[10*R]*v[13*R] - v[11*R]*v[12*R];
    }
}

struct Terms { Z A, F, P; };
__device__ inline Terms read_level(
        const Z *s, int p, int P, int R, int nc, double x, double y) {
    Z fx=s[P+p], fy=s[2*P+p];
    double inv=1./R;
    // F = div(|grad w| grad w). Each D2Z forward is unnormalized.
    Z div={-(x*fx.y+y*fy.y)*inv, (x*fx.x+y*fy.x)*inv};
    return {scale(s[p],inv), div, nc==4 ? scale(s[3*P+p],inv) : Z{}};
}

// Per-member Parseval sums for the triangular SDMM-2 equations.
extern "C" __global__ void dyn_coefficients(
        int N, int U, int P, int R, int nc, double ratio, const int *offset, const double *T,
        const Z *spectrum, double *obs) {
    int b=blockIdx.x, h=N/2, row=h+1;
    const Z *s=spectrum+b*2*nc*P;
    double *d=obs+b*STRIDE;
    if(d[FAILED]!=0.) return;
    double acc[5]={};
    for(int j=threadIdx.x;j<U;j+=256) {
        int p=offset[j];
        if(p<0 || j==0) continue;
        int x=j%row, y=j/row;
        if(y>h) y-=N;
        Terms lo=read_level(s,p,P,R,nc,x,y);
        Terms hi=read_level(s+nc*P,p,P,R,nc,x,y);
        double t=T[j], weight=x==0 ? 1. : 2.;
        Z L=add(scale(lo.A,t),scale(hi.A,-1.)); // J(Tw) - T J(w)
        // Same dimensionless Leith coefficient at both levels gives (2d/d)^3.
        // The fixed dimensional coefficient sensitivity case uses ratio=1.
        Z M=add(scale(hi.F,ratio),scale(lo.F,-t));
        acc[0]+=weight*dot(L,M);
        acc[1]+=weight*dot(M,M);
        if(nc==4) {
            Z H=add(hi.P,scale(lo.P,-t));
            acc[2]+=weight*dot(L,H);
            acc[3]+=weight*dot(M,H);
            acc[4]+=weight*dot(H,H);
        }
    }
    int tid=threadIdx.x, lane=tid%32, warp=tid/32;
    __shared__ double partial[5][8];
    #pragma unroll
    for(int j=0;j<5;++j) {
        #pragma unroll
        for(int k=16;k;k/=2) acc[j]+=__shfl_down_sync(0xffffffff,acc[j],k);
        if(!lane) partial[j][warp]=acc[j];
    }
    __syncthreads();
    if(warp) return;
    #pragma unroll
    for(int j=0;j<5;++j) {
        acc[j]=lane<8 ? partial[j][lane] : 0.;
        #pragma unroll
        for(int k=4;k;k/=2) acc[j]+=__shfl_down_sync(0xffffffff,acc[j],k);
    }
    if(lane) return;
    // No clipping or absolute-value correction. A zero column contributes
    // no coefficient in the sequential solve. Leave nonfinite failures visible.
    double bsv=acc[1]==0. ? 0. : acc[0]/acc[1];
    double angm=(nc==3 || acc[4]==0.) ? 0. : (acc[2]-bsv*acc[3])/acc[4];
    d[B_SV]=bsv;
    d[A_NGM]=angm;
    d[ZERO_M]+=acc[1]==0.;
    d[ZERO_H]+=nc==4 && acc[4]==0.;
    d[NEG_B]+=bsv<0.;
    d[NEG_A]+=angm<0.;
}

extern "C" __global__ void dyn_update(
        int B, int N, int stage, int U, int P, int R, int nc, double beta,
        const int *offset, const Z *spectrum, const double *obs,
        const double *linear, const double *addend, const double *force,
        Z *w, Z *acc, Z *probe) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*U) return;
    int j=i%U, b=i/U, p=offset[j], h=N/2;
    const double *d=obs+b*STRIDE;
    if(p<0 || j==0 || d[FAILED]!=0.) {
        if(stage<0) probe[i]={};
        else { w[i]={}; acc[i]={}; }
        return;
    }
    int x=j%(h+1), y=j/(h+1);
    if(y>h) y-=N;
    Terms lo=read_level(spectrum+b*2*nc*P,p,P,R,nc,x,y);
    Z rhs=add(lo.A,scale(lo.F,d[B_SV]));
    if(nc==4) rhs=add(rhs,scale(lo.P,d[A_NGM]));
    if(stage<0) {
        probe[i]=rhs;
        return;
    }
    Z f=add(rhs,scale(acc[i],beta));
    f.x+=force[j];
    acc[i]=f;
    w[i]=add(scale(w[i],linear[stage*U+j]),scale(f,addend[stage*U+j]));
}
