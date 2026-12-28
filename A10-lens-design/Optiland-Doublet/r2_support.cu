// Reuse the directed interval type from r2_boundkernel.cu.
// One block for each lens, field and mechanical partial derivative.
namespace {
struct D {
    I x,d;
    __device__ D(I p):x(p),d(0.){}
    __device__ D(I p,I q):x(p),d(q){}
};
__device__ __forceinline__ D operator+(D x,D y){return {x.x+y.x,x.d+y.d};}
__device__ __forceinline__ D operator-(D x,D y){return {x.x-y.x,x.d-y.d};}
__device__ __forceinline__ D operator*(D x,D y){return {x.x*y.x,x.x*y.d+x.d*y.x};}
__device__ __forceinline__ D operator*(I v,D x){return {v*x.x,v*x.d};}
__device__ __forceinline__ D dsq(D x){return {sq(x.x),I(2.)*x.x*x.d};}
__device__ __forceinline__ D dinv(D x,bool &valid){
    const I v=invpos(x.x,valid);
    return {v,-sq(v)*x.d};
}
__device__ __forceinline__ D droot(D x,bool &valid){
    const I v=root(x.x,valid);
    return {v,I(.5)*invpos(v,valid)*x.d};
}
}
extern "C" __global__ void dual_support(
        const double *g,const double *prescr,const double *aim,const double *pupil,
        const double *angles,const double *center,const double *means,
        double *output,int *valid_out){
    const int lens=blockIdx.x,field=blockIdx.y,axis=blockIdx.z,tid=threadIdx.x;
    g+=6*lens;prescr+=14*lens;aim+=3*lens;angles+=4*field;
    center+=4*3072*(3*lens+field);means+=4*(3*lens+field);
    const I mx(means[0],means[1]),my(means[2],means[3]);
    const I sensor=aim[0];
    I dp=0.,dh=0.;
    bool valid=true;
    #pragma unroll 1
    for(int q=tid;q<3072;q+=256){
        const int line=q>>10;
        const double *pt=pupil+3*(q&1023);
        const I weight=I(pt[2])*invpos(I(3.),valid);
        const I qx=I(center[4*q],center[4*q+1])-mx;
        const I qy=I(center[4*q+2],center[4*q+3])-my;
        D X{I(6.25)*I(pt[0])},Y{I(6.25)*I(pt[1])},l{I(0.)};
        D m{I(angles[0],angles[1])},w{I(angles[2],angles[3])};
        I n1=1.;
        #pragma unroll 1
        for(int j=0;j<4;j++){
            const I u(prescr[2*j],prescr[2*j+1]);
            const D c(u,j==axis?-sq(u):I(0.));
            const I t0=j==3?sensor:I(prescr[8+2*j],prescr[9+2*j]);
            const D t(t0,j+4==axis?I(1.):I(0.));
            const I n2=(j&1)?I(1.):I(g[3*(j/2)+line]);
            const I eta=n1*invpos(n2,valid);n1=n2;
            const D rr=dsq(X)+dsq(Y);
            const D B=w-c*(X*l+Y*m);
            valid &= B.x.a>0.;
            const D a=droot(dsq(B)-dsq(c)*rr,valid);
            const D length=c*rr*dinv(B+a,valid);
            const D x=X+length*l,y=Y+length*m,h=length*w;
            const D ct=droot(D(I(1.))-sq(eta)*(D(I(1.))-dsq(a)),valid);
            const D K=ct-eta*a;
            const D nz=D(I(1.))-c*h;
            valid &= nz.x.a>0.;
            l=eta*l-K*c*x;m=eta*m-K*c*y;w=eta*w+K*nz;
            const D step=(t-h)*dinv(w,valid);
            X=x+l*step;Y=y+m*step;
        }
        const D invW=dinv(w,valid);
        const D u=l*invW,v=m*invW;
        // q is the *centered* exact nominal image. It annihilates all shifts
        // of the image and slope centroids, so no centroid derivatives enter.
        dp=dp+weight*(qx*X.d+qy*Y.d);
        dh=dh+weight*(qx*u.d+qy*v.d);
    }
    if(!valid)atomicExch(valid_out+lens,0);
    __shared__ double acc[4][256];
    acc[0][tid]=dp.a;acc[1][tid]=dp.b;acc[2][tid]=dh.a;acc[3][tid]=dh.b;
    for(int jump=128;jump>0;jump>>=1){
        __syncthreads();
        if(tid<jump){
            #pragma unroll
            for(int j=0;j<4;j++){
                const double a=acc[j][tid],b=acc[j][tid+jump];
                acc[j][tid]=j%2?__dadd_ru(a,b):__dadd_rd(a,b);
            }
        }
    }
    if(tid==0){
        output+=4*((lens*3+field)*7+axis);
        #pragma unroll
        for(int j=0;j<4;j++)output[j]=acc[j][0];
    }
}
