// Directed CUDA binary64 formulas. All values use binary64, disable implicit contraction.
// For each lens x field, reduce all 3*1024 rays to centered A, B, C intervals.
namespace {
struct Interval {
    double a,b;
    __device__ explicit Interval() {}
    __device__ Interval(double x):a(x),b(x){}
    __device__ Interval(double x,double y):a(x),b(y){}
};
using I = Interval;
__device__ __forceinline__ I operator-(I x){return {-x.b,-x.a};}
__device__ __forceinline__ I operator+(I x,I y){return {__dadd_rd(x.a,y.a),__dadd_ru(x.b,y.b)};}
__device__ __forceinline__ I operator-(I x,I y){return {__dsub_rd(x.a,y.b),__dsub_ru(x.b,y.a)};}
__device__ __forceinline__ I operator*(I x,I y){
    return {fmin(fmin(__dmul_rd(x.a,y.a),__dmul_rd(x.a,y.b)),
                 fmin(__dmul_rd(x.b,y.a),__dmul_rd(x.b,y.b))),
            fmax(fmax(__dmul_ru(x.a,y.a),__dmul_ru(x.a,y.b)),
                 fmax(__dmul_ru(x.b,y.a),__dmul_ru(x.b,y.b)))};
}
__device__ __forceinline__ I sq(I x){
    if(x.a>=0.)return {__dmul_rd(x.a,x.a),__dmul_ru(x.b,x.b)};
    if(x.b<=0.)return {__dmul_rd(x.b,x.b),__dmul_ru(x.a,x.a)};
    return {0.,fmax(__dmul_ru(x.a,x.a),__dmul_ru(x.b,x.b))};
}
__device__ __forceinline__ I invpos(I x,bool &valid){
    valid &= x.a>0.;
    return {__ddiv_rd(1.,x.b),__ddiv_ru(1.,x.a)};
}
__device__ __forceinline__ I root(I x,bool &valid){
    valid &= x.a>0.;
    return {__dsqrt_rd(x.a),__dsqrt_ru(x.b)};
}
}
extern "C" __global__ void allpairs_bound(
        const double *g,const double *prescr,const double *aim,const double *pupil,
        const double *angles,double *output,int *valid_out){
    const int lens=blockIdx.x,field=blockIdx.y,tid=threadIdx.x;
    g+=6*lens;
    prescr+=14*lens;
    aim+=3*lens;
    angles+=4*field;
    const I sensor=aim[0];
    const I y0=aim[1]*angles[0]/angles[2];
    const I v0=aim[2]*angles[0]/angles[2];
    I sx=0.,sy=0.,su=0.,sv=0.,sa=0.,sb=0.,sc=0.,sw=0.;
    bool valid=true;
    #pragma unroll 1
    for(int q=tid;q<3072;q+=256){
        const int line=q>>10;
        const double *pt=pupil+3*(q&1023);
        const I weight=I(pt[2])*invpos(I(3.),valid);
        I X=I(6.25)*I(pt[0]),Y=I(6.25)*I(pt[1]),l=0.;
        I m(angles[0],angles[1]),w(angles[2],angles[3]);
        I n1=1.;
        #pragma unroll 1
        for(int j=0;j<4;j++){
            const I c(prescr[2*j],prescr[2*j+1]);
            const I t=j==3?sensor:I(prescr[8+2*j],prescr[9+2*j]);
            const I n2=(j&1)?I(1.):I(g[3*(j/2)+line]);
            const I eta=n1*invpos(n2,valid);n1=n2;
            const I rr=sq(X)+sq(Y);
            const I B=w-c*(X*l+Y*m);
            valid &= B.a>0.;
            const I a=root(sq(B)-sq(c)*rr,valid);
            const I length=c*rr*invpos(B+a,valid);
            const I x=X+length*l,y=Y+length*m,h=length*w;
            const I ct=root(I(1.)-sq(eta)*(I(1.)-sq(a)),valid);
            const I K=ct-eta*a;
            const I nz=I(1.)-c*h;
            valid &= nz.a>0.;
            l=eta*l-K*c*x;m=eta*m-K*c*y;w=eta*w+K*nz;
            const I step=(t-h)*invpos(w,valid);
            X=x+l*step;Y=y+m*step;
        }
        const I invW=invpos(w,valid);
        const I x=X,y=Y-y0,u=l*invW,v=m*invW-v0;
        sw=sw+weight;
        sx=sx+weight*x;sy=sy+weight*y;su=su+weight*u;sv=sv+weight*v;
        sa=sa+weight*(sq(x)+sq(y));sb=sb+weight*(x*u+y*v);sc=sc+weight*(sq(u)+sq(v));
    }
    if(!valid)atomicExch(valid_out+lens,0);
    __shared__ double values[8][256][2];
    I local[8]={sw,sx,sy,su,sv,sa,sb,sc};
    #pragma unroll
    for(int j=0;j<8;j++){values[j][tid][0]=local[j].a;values[j][tid][1]=local[j].b;}
    for(int jump=128;jump>0;jump>>=1){
        __syncthreads();
        if(tid<jump){
            #pragma unroll
            for(int j=0;j<8;j++){
                values[j][tid][0]=__dadd_rd(values[j][tid][0],values[j][tid+jump][0]);
                values[j][tid][1]=__dadd_ru(values[j][tid][1],values[j][tid+jump][1]);
            }
        }
    }
    if(tid==0){
        #pragma unroll
        for(int j=0;j<8;j++)local[j]=I(values[j][0][0],values[j][0][1]);
        const I norm=invpos(local[0],valid);
        const I A=local[5]-(sq(local[1])+sq(local[2]))*norm;
        const I B=local[6]-(local[1]*local[3]+local[2]*local[4])*norm;
        const I C=local[7]-(sq(local[3])+sq(local[4]))*norm;
        if(!valid)atomicExch(valid_out+lens,0);
        output+=6*(lens*3+field);
        output[0]=A.a;output[1]=A.b;output[2]=B.a;
        output[3]=B.b;output[4]=C.a;output[5]=C.b;
    }
}
