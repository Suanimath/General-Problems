// LES_w_TR in normalized filtered vorticity plus traceless stress coordinates.
// All transforms are batched real cuFFT on M=3N/2. Each D2Z needs 1/M^2.
using Z = double2;
enum { NF=18, NC=6, STRIDE=24, NSTEP=4, FAILED=5, ETA_W=17, ETA_R=18 };
__device__ inline Z add(Z a,Z b) { return {a.x+b.x,a.y+b.y}; }
__device__ inline Z mul(Z a,double k) { return {k*a.x,k*a.y}; }
__device__ inline Z rot(Z a,double k) { return {-k*a.y,k*a.x}; }
__device__ inline double sq(double x) { return x*x; }

extern "C" __global__ void ng_pack(
        int B,int N,int U,int P,const int *idx,const double *info,
        const Z *w,const Z *stress,Z *out) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*P) return;
    int b=i/P,p=i%P,j=idx[p];
    out+=b*NF*P+p;
    if(j<0) {
        #pragma unroll
        for(int c=0;c<NF;++c) out[c*P]={};
        return;
    }
    int half_n=N/2, row=half_n+1, iy=j/row;
    double x=j%row, y=iy>half_n?iy-N:iy;
    Z z=w[b*U+j], psi=mul(z,info[U+j]);
    Z u=rot(psi,y), v=rot(psi,-x);
    out[0]=u;
    out[P]=v;
    out[2*P]=rot(u,x);              // ux ; vy=-ux
    out[3*P]=rot(u,y);              // uy
    out[4*P]=rot(v,x);              // vx
    out[5*P]=mul(u,-x*x);           // uxx ; vxy=-uxx
    out[6*P]=mul(u,-x*y);           // uxy ; vyy=-uxy
    out[7*P]=mul(u,-y*y);
    out[8*P]=mul(v,-x*x);
    out[9*P]=mul(z,x*y);            // dx Lap u ; dy Lap v=-dx Lap u
    out[10*P]=mul(z,y*y);           // dy Lap u
    out[11*P]=mul(z,-x*x);          // dx Lap v
    Z r=stress[b*2*U+j], s=stress[(b*2+1)*U+j];
    out[12*P]=r;                    // Rxx=-Ryy (mean allowed)
    out[13*P]=s;                    // Rxy=Ryx
    out[14*P]=rot(r,x);
    out[15*P]=rot(r,y);
    out[16*P]=rot(s,x);
    out[17*P]=rot(s,y);
}

extern "C" __global__ void ng_products(
        int B,int R,double a,const double *v,double *out,double *means) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*R) return;
    int l=i/R,j=i%R;
    v+=l*NF*R+j;
    out+=l*NC*R+j;
    means+=l*2*R+j;
    double u=v[0], w=v[R], ux=v[2*R], uy=v[3*R], vx=v[4*R];
    double uxx=v[5*R], uxy=v[6*R], uyy=v[7*R], vxx=v[8*R];
    double r=v[12*R], s=v[13*R];
    double b=.5*a*a;
    // Traceless (u_i u_j + NGM4). For dealiased incompressible advection
    // -div(u_i u_j) is the advective form used in LES_w_TR.
    out[0]=.5*(sq(u)-sq(w)) + .5*a*(sq(uy)-sq(vx))
           + .5*b*(-sq(uxx)+sq(uxy)+sq(uyy)-sq(vxx));
    out[R]=u*w+a*ux*(vx-uy)+b*(uxx*vxx-2.*uxx*uxy-uyy*uxy);

    double spin=vx-uy, sum=vx+uy;
    double I=sqrt(4.*sq(ux)+sq(sum)+sq(spin));
    double k=.25*a*a*a*(2.*sq(v[9*R])+sq(v[10*R])+sq(v[11*R]));
    // Transport and local damping are not smoothed.
    out[2*R]=-u*v[14*R]-w*v[15*R]-.15*I*r;
    out[3*R]=-u*v[16*R]-w*v[17*R]-.15*I*s;
    // Only production and k*S receive the Gaussian of width 1.5*Delta.
    out[4*R]=-spin*s + k*ux;
    out[5*R]= spin*r + .5*k*sum;
    means[0]=sqrt(sqrt(2.*(sq(r)+sq(s))));
    means[R]=I;
}

extern "C" __global__ void ng_average(
        int R,int stage,double a3,double delta,const double *means,
        double *hyper,double *obs) {
    int b=blockIdx.x,tid=threadIdx.x,lane=tid%32,warp=tid/32;
    means+=b*2*R;
    double x=0., y=0.;
    for(int j=tid;j<R;j+=256) {
        x+=means[j];
        y+=means[R+j];
    }
    __shared__ double sums[2][8];
    #pragma unroll
    for(int d=16;d;d/=2) {
        x+=__shfl_down_sync(0xffffffff,x,d);
        y+=__shfl_down_sync(0xffffffff,y,d);
    }
    if(!lane) {
        sums[0][warp]=x;
        sums[1][warp]=y;
    }
    __syncthreads();
    if(warp) return;
    x=lane<8 ? sums[0][lane] : 0.;
    y=lane<8 ? sums[1][lane] : 0.;
    #pragma unroll
    for(int d=4;d;d/=2) {
        x+=__shfl_down_sync(0xffffffff,x,d);
        y+=__shfl_down_sync(0xffffffff,y,d);
    }
    if(lane) return;
    double eta=x*a3/(4.*delta*R), eta_r=y*a3/R;
    hyper[2*b]=eta;
    hyper[2*b+1]=eta_r;
    if(stage>=0 && obs[b*STRIDE+FAILED]==0.) {
        obs[b*STRIDE+ETA_W]=eta;
        obs[b*STRIDE+ETA_R]=eta_r;
    }
}

// A single coefficient from the incoming stage is used on both CN sides.
__device__ inline void evolve(
        Z rhs,double beta,double gamma_dt,double mu_rate,Z &state,Z &acc) {
    acc=add(rhs,mul(acc,beta));
    state=mul(add(mul(state,1.-mu_rate),mul(acc,gamma_dt)),1./(1.+mu_rate));
}

extern "C" __global__ void ng_step(
        int B,int N,int stage,int U,int P,int R,double beta,double gamma_dt,
        double mu,double nu,const int *offset,const double *info,const double *gen,
        const double *force,const double *hyper,const double *obs,const Z *result,
        Z *w,Z *stress,Z *acc,Z *r_acc,Z *probe,Z *r_probe) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*U) return;
    int b=i/U,j=i%U,p=offset[j],l=2*b*U+j;
    if(p<0 || obs[b*STRIDE+FAILED]!=0.) {
        if(stage<0) { probe[i]={}; r_probe[l]={}; r_probe[l+U]={}; }
        else {
            w[i]={}; acc[i]={};
            stress[l]={}; stress[l+U]={}; r_acc[l]={}; r_acc[l+U]={};
        }
        return;
    }
    int h=N/2,iy=j/(h+1);
    double x=j%(h+1), y=iy>h?iy-N:iy;
    const Z *s=result+b*NC*P+p;
    Z tx=add(mul(s[0],1./R),stress[l]);
    Z ty=add(mul(s[P],1./R),stress[l+U]);
    // curl(-div tau) removes the pressure/Leray projection exactly.
    Z fw=add(mul(tx,-2.*x*y),mul(ty,x*x-y*y));
    Z fr=mul(add(s[2*P],mul(s[4*P],gen[j])),1./R);
    Z fs=mul(add(s[3*P],mul(s[5*P],gen[j])),1./R);
    if(stage<0) {
        probe[i]=fw;
        r_probe[l]=fr; r_probe[l+U]=fs;
        return;
    }
    double q=info[j], q3=q*q*q;
    double rate_w=nu*q+.1+hyper[2*b]*q3;
    double rate_r=nu*q+hyper[2*b+1]*q3;
    fw.x+=force[j];
    evolve(fw,beta,gamma_dt,mu*rate_w,w[i],acc[i]);
    evolve(fr,beta,gamma_dt,mu*rate_r,stress[l],r_acc[l]);
    evolve(fs,beta,gamma_dt,mu*rate_r,stress[l+U],r_acc[l+U]);
}

// Match Batch.finish's sticky failure and additionally detect nonfinite memory.
// Do not bound or clip any finite stress component.
extern "C" __global__ void ng_check(int U,Z *w,Z *stress,double *obs) {
    int b=blockIdx.x;
    double *d=obs+b*STRIDE;
    stress+=b*2*U;
    int bad=d[FAILED]!=0.;
    for(int j=threadIdx.x;j<2*U;j+=256)
        bad|=!isfinite(stress[j].x) || !isfinite(stress[j].y);
    if(__syncthreads_or(bad)) {
        if(!threadIdx.x && d[FAILED]==0.) d[FAILED]=d[NSTEP];
        for(int j=threadIdx.x;j<U;j+=256) {
            w[b*U+j]={}; stress[j]={}; stress[j+U]={};
        }
    }
}
