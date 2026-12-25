// Independent sequential sphere tracer, transverse optical momentum at vertex planes.
// Build with build.sh. All quantities are double precision, without fast math.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <array>

namespace {
using std::sqrt;
constexpr int N=5;
struct D {
    double v,d[N];
    D(double v=0.):v(v),d{}{}
};
D operator+(const D &a,const D &b){
    D c(a.v+b.v);
    for(int i=0;i<N;i++) c.d[i]=a.d[i]+b.d[i];
    return c;
}
D operator-(const D &a,const D &b){
    D c(a.v-b.v);
    for(int i=0;i<N;i++) c.d[i]=a.d[i]-b.d[i];
    return c;
}
D operator*(const D &a,const D &b){
    D c(a.v*b.v);
    for(int i=0;i<N;i++) c.d[i]=a.d[i]*b.v+b.d[i]*a.v;
    return c;
}
D operator/(const D &a,const D &b){
    D c(a.v/b.v);
    for(int i=0;i<N;i++) c.d[i]=(a.d[i]-c.v*b.d[i])/b.v;
    return c;
}
D sqrt(const D &a){
    D c(std::sqrt(a.v));
    for(int i=0;i<N;i++) c.d[i]=a.d[i]*(.5/c.v);
    return c;
}
inline double val(double a){return a;}
inline double val(const D &a){return a.v;}
inline void set(double& a,double x,int){a=x;}
inline void set(D& a,double x,int i){a=D(x);a.d[i]=1.;}
inline void put(double* p,double x){p[0]=x;}
inline void put(double* p,const D &x){
    p[0]=x.v;
    for(int i=0;i<N;i++) p[i+1]=x.d[i];
}
template<class T> struct Matrix {
    T a=1,b=0,c=0,d=1;
    void advance(T power,double distance){
        c=c-power*a; d=d-power*b;
        a=a+distance*c; b=b+distance*d;
    }
};
// Input spec: f, F-number, then six gaps including the stop split, then
// n_d of three glasses. The sixth curvature and the image distance are solved.
template<class T> int run(const double *x,const double *spec,const double *nodes,
                          int n,double* out,double *geom){
    constexpr int stride=std::is_same<T,D>::value ? N+1:1;
    T c[6];
    for(int i=0;i<N;i++) set(c[i],x[i],i);
    double t[5]={spec[2],spec[3],spec[4],spec[5]+spec[6],spec[7]};
    double i0[7]={1,spec[8],1,spec[9],1,spec[10],1};
    Matrix<T> para;
    T stop=0;
    for(int i=0;i<5;i++){
        para.advance(c[i]*(i0[i+1]-i0[i]),t[i]/i0[i+1]);
        if(i==3) stop=(para.a-spec[6]*para.c)*(spec[0]/(2.*spec[1]));
    }
    if(std::abs(val(para.a))<1e-12 || std::abs(val(stop))<1e-12) return 1;
    c[5]=(para.c+1./spec[0])/(para.a*(1-i0[5]));
    T image=spec[0]*para.a;
    geom[0]=val(c[5]); geom[1]=val(image); geom[2]=std::abs(val(stop));
    T ep=0,rad=0;
    double nk[7]={1,0,1,0,1,0,1};
    for(int j=0;j<n;j++){
        const double *p=nodes+7*j; // n1,n2,n3, sin,cos, px,py
        if(j==0 || nk[1]!=p[0] || nk[3]!=p[1] || nk[5]!=p[2]){
            nk[1]=p[0];nk[3]=p[1];nk[5]=p[2];
            Matrix<T> m;
            for(int i=0;i<4;i++)
                m.advance(c[i]*(nk[i+1]-nk[i]),(i==3?spec[5]:t[i])/nk[i+1]);
            if(std::abs(val(m.a))<1e-12) return 1;
            ep=m.b/m.a;
            rad=stop/m.a;
            if(val(rad)<0) rad=rad*(-1.);
        }
        T X=rad*p[5],Y=rad*p[6]-ep*(p[3]/p[4]);
        T U=0,V=p[3],W=p[4];
        double prev=std::min(0.,val(ep))-.1*(t[0]+t[1]+t[2]+t[3]+t[4]+std::abs(val(image)));
        for(int i=0;i<6;i++){
            T S=X*X+Y*Y, B=W-c[i]*(X*U+Y*V);
            double n2=nk[i]*nk[i],delta=nk[i+1]*nk[i+1]-n2;
            T disc=B*B-c[i]*c[i]*n2*S;
            if(!(val(disc)>0 && val(disc)+delta>0 && val(B)>0)) return 2;
            T root=sqrt(disc),tau=c[i]*S/(B+root);
            // Ensure the root selected at the previous physical point also
            // lies on this branch. The alternative root may be on the same cap.
            if(val(B)-val(c[i])*n2*prev/val(W)<=0 && val(W)*(val(B)+val(root))<=n2) return 6;
            T h=X+tau*U,k=Y+tau*V,z=tau*W;
            if(i<5) prev=(i==3?-spec[6]:val(z)-t[i]);
            if(!(val(c[i]*z)<1.)) return 3;
            T mu=delta/(root+sqrt(disc+delta));
            U=U-mu*c[i]*h; V=V-mu*c[i]*k; W=W+mu*(1.-c[i]*z);
            if(!(val(W)>0)) return 4;
            T l=((i==5?image:T(t[i]))-z)/W;
            X=h+l*U; Y=k+l*V;
        }
        if(!std::isfinite(val(X)) || !std::isfinite(val(Y))) return 5;
        put(out+2*j*stride,X);
        put(out+(2*j+1)*stride,Y);
    }
    return 0;
}
} // namespace
extern "C" int trace5(int deriv,const double *x,const double *spec,const double *nodes,
                       int n,double *out,double *geom){
    return deriv?run<D>(x,spec,nodes,n,out,geom):run<double>(x,spec,nodes,n,out,geom);
}
