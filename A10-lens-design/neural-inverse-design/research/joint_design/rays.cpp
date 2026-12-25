// J02. Sequential spherical optics in transverse optical momentum.
// Input x stores 100*curvature[8], physical thickness[11], and n[6].
// Jacobian differentiates at fixed normalized pupil, including f and EPL.
#include <cmath>
#include <algorithm>
#include <limits>
namespace {
constexpr int M=25,N=11;
#ifdef DG_OPTICS
// DG: two powered cemented interfaces and fixed air spaces around the stop.
// fn carries the entrance pupil diameter. The common API remains internal.
constexpr int ic[]={0,1,2,3,4,-1,5,6,7,8,9};
constexpr int it[]={10,11,12,13,-1,-1,14,15,16,17,18};
constexpr double fixed(int i){return i==4?14.2530593:12.4281291;}
#else
constexpr int ic[]={0,1,2,-1,3,-1,4,-1,5,6,7};
constexpr int it[]={8,9,10,11,12,13,14,15,16,17,18};
constexpr double fixed(int){return 0.;}
#endif
constexpr int in[]={19,-1,20,21,-1,-1,22,23,-1,24,-1};
struct V {
    double a,d[M]{};
    V(double h=0.):a(h){}
};
inline V operator+(const V &a,const V &b){
    V x(a.a+b.a);for(int j=0;j<M;j++)x.d[j]=a.d[j]+b.d[j];return x;
}
inline V operator-(const V &a,const V &b){
    V x(a.a-b.a);for(int j=0;j<M;j++)x.d[j]=a.d[j]-b.d[j];return x;
}
inline V operator*(const V &a,const V &b){
    V x(a.a*b.a);for(int j=0;j<M;j++)x.d[j]=a.d[j]*b.a+a.a*b.d[j];return x;
}
inline V operator/(const V &a,const V &b){
    V x(a.a/b.a);for(int j=0;j<M;j++)x.d[j]=(a.d[j]-x.a*b.d[j])/b.a;return x;
}
void store(double *o,const V &s){
    *o=s.a;for(int j=0;j<M;j++)o[j+1]=s.d[j];
}
void first_order(const double*x,V &F,V &EP,V &BFL,V &stop) {
    V a=1.,b=0.,r=0.,s=1.,n=1.;
    V work[M];for(int j=0;j<M;j++){work[j].a=x[j];work[j].d[j]=1.;}
    for(int i=0;i<N;i++){
        V n2=in[i]>=0?work[in[i]]:V(1.);
        if(i==5){EP=b/a;stop=a;}
        V k=ic[i]>=0?work[ic[i]]*.01:V(0.);
        V phi=k*(n2-n);
        r=r-phi*a;s=s-phi*b;
        if(i==N-1){F=V(-1.)/r;BFL=F*a;}
        V t=(it[i]<0?V(fixed(i)):work[it[i]])/n2;
        a=a+r*t;b=b+s*t;
        n=n2;
    }
}
template<bool jac,bool spectral=false> int scan(const double*x,double fn,const double*px,int count,double *out,double *diag,
                       const double *wave){
    V f,ep,bfl,stop;first_order(x,f,ep,bfl,stop);
    store(diag,f);store(diag+26,ep);store(diag+52,bfl);store(diag+78,stop);
    if(!(std::abs(f.a)>1.e-6&&std::abs(f.a)<1.e6&&std::abs(ep.a)<1.e6))return 1;
    constexpr int K=M+(spectral?2:0);
    // In spectral mode the last two columns differentiate pupil placement
    // w.r.t. primary f and EP, at fixed 6 material indices for this line.
    // The first 19 columns already include the primary pupil derivative.
#ifdef DG_OPTICS
    V rad(.5*fn);
#else
    V rad=f*std::copysign(.5/fn,f.a);
#endif
    double minstep=std::numeric_limits<double>::infinity(),mincos=1.,maxrad[N]={};
    double aperture[N][K]={};
    for(int k=0;k<count;k++){
        const double *p=px+5*k;
        double X=rad.a*p[0],Y=rad.a*p[1]-ep.a*p[4],u=0.,v=p[2],w=p[3],n=1.;
        double dx[K],dy[K],du[K]{},dv[K]{};
        if constexpr(jac){
            for(int j=0;j<(spectral?19:M);j++){
                dx[j]=rad.d[j]*p[0];dy[j]=rad.d[j]*p[1]-ep.d[j]*p[4];
            }
            if constexpr(spectral){
                for(int j=19;j<M;j++)dx[j]=dy[j]=0.;
#ifdef DG_OPTICS
                dx[M]=dy[M]=0.;
#else
                dx[M]=std::copysign(.5/fn,f.a)*p[0];dy[M]=std::copysign(.5/fn,f.a)*p[1];
#endif
                dx[M+1]=0.;dy[M+1]=-p[4];
            }
        }
        double previous=0.;
        for(int i=0;i<N;i++){
            const double c=ic[i]>=0?.01*x[ic[i]]:0.,d=it[i]<0?fixed(i):x[it[i]];
            const double ns=in[i]>=0?(wave?wave[in[i]-19]:x[in[i]]):1.;
            const double B=w-c*(X*u+Y*v),R2=X*X+Y*Y;
            const double d2=ns*ns-n*n;
            const double disc=B*B-c*c*n*n*R2;
            if(!(B>0&&disc>0&&disc+d2>0))return 10+i;
            const double a=std::sqrt(disc),b=std::sqrt(disc+d2);
            const double z=c*R2*w/(B+a);
            const double U=u/w,Vv=v/w;
            const double h=X+z*U,l=Y+z*Vv,cap=1.-c*z;
            if(!(cap>0))return 30+i;
            const double t=d2/(a+b);
            const double un=u-t*c*h,vn=v-t*c*l,wn=w+t*cap;
            if(!(wn>0))return 50+i;
            const double hu=un/wn,hv=vn/wn;
            if(i!=0)minstep=std::min(minstep,z-previous);
            previous=z-d;
            mincos=std::min(mincos,std::min(a/n,b/ns));
            double r2=h*h+l*l;
            bool newmax=r2>maxrad[i];
            if(newmax)maxrad[i]=r2;
            if constexpr(jac){
                // Implicit cap differential and tangential Snell continuity.
                const double gx=c*h/cap,gy=c*l/cap;
                const double iz=1./(1.-gx*U-gy*Vv),ip=1./(1.-gx*hu-gy*hv);
                const double hc=(r2+z*z)/(2.*cap);
                const int old=i==0?-1:in[i-1];
                const double ca=c/cap,cb=1./(cap*cap);
                const double s0=1./w,s1=1./wn;
                const double step=d-z;
                // Keep the common update free of a square root or division per parameter.
                for(int j=0;j<K;j++){
                    const double dc=j==ic[i]?.01:0.;
                    const double dw=(j==old?n*s0:0.)-U*du[j]-Vv*dv[j];
                    const double ex=dx[j]+z*s0*(du[j]-U*dw);
                    const double ey=dy[j]+z*s0*(dv[j]-Vv*dw);
                    const double dz=(gx*ex+gy*ey+hc*dc)*iz;
                    const double dh=ex+U*dz,dl=ey+Vv*dz;
                    const double coeff=(dc+c*c*dz)*cb;
                    const double dgx=ca*dh+coeff*h,dgy=ca*dl+coeff*l;
                    const double level=j==in[i]?ns*s1:0.;
                    const double ax=du[j]+gx*(dw-level)+(w-wn)*dgx;
                    const double ay=dv[j]+gy*(dw-level)+(w-wn)*dgy;
                    const double factor=(hu*ax+hv*ay)*ip;
                    du[j]=ax+gx*factor;dv[j]=ay+gy*factor;
                    const double denom=level-factor;
                    const double e=(j==it[i]?1.:0.)-dz;
                    dx[j]=dh+hu*e+(du[j]-hu*denom)*(step*s1);
                    dy[j]=dl+hv*e+(dv[j]-hv*denom)*(step*s1);
                    if(newmax)aperture[i][j]=2.*(h*dh+l*dl);
                }
            }
            X=h+(d-z)*hu;Y=l+(d-z)*hv;
            u=un;v=vn;w=wn;n=ns;
        }
        minstep=std::min(minstep,-previous);
        if(!std::isfinite(X)||!std::isfinite(Y))return 99;
        double *pout=out+2*k*(jac?K+1:1);
        *pout=X;pout[jac?K+1:1]=Y;
        if constexpr(jac){
            for(int j=0;j<K;j++){pout[j+1]=dx[j];pout[j+K+2]=dy[j];}
        }
    }
    diag[104]=minstep;diag[105]=mincos;
    for(int i=0;i<N;i++){
        diag[106+i*(K+1)]=std::sqrt(maxrad[i]);
        for(int j=0;j<K;j++)diag[107+i*(K+1)+j]=maxrad[i]>0.?aperture[i][j]/(2.*std::sqrt(maxrad[i])):0.;
    }
    return 0;
}
}
extern "C" int six_trace(const double*x,double fn,const double*px,int count,int derivatives,
        double*out,double*diag,const double*wave){
    if(derivatives && wave)return scan<true,true>(x,fn,px,count,out,diag,wave);
    if(derivatives)return scan<true>(x,fn,px,count,out,diag,wave);
    return scan<false>(x,fn,px,count,out,diag,wave);
}
