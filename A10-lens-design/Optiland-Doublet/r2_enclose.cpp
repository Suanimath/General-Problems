// Interval derivatives of the finite-sample geometric RMS, front tangent stop.
#include <algorithm>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <limits>
#include <vector>
using namespace std;

namespace {
static_assert(numeric_limits<double>::is_iec559);
constexpr int D=8, K=D*(D+1)/2;
struct Invalid {};
double widths[D];
inline double lo(double x){ return nextafter(x,-INFINITY); }
inline double hi(double x){ return nextafter(x,INFINITY); }
struct I {
    double a,b;
    I(double x=0.):a(x),b(x){}
    I(double l,double u):a(l),b(u){}
    double mag() const { return max(fabs(a),fabs(b)); }
};
I operator-(I u){return {-u.b,-u.a};}
I operator+(I u,I v){return {lo(u.a+v.a),hi(u.b+v.b)};}
I operator-(I u,I v){return {lo(u.a-v.b),hi(u.b-v.a)};}
I operator*(I u,I v){
    double a=u.a*v.a,b=u.a*v.b,c=u.b*v.a,d=u.b*v.b;
    return {lo(min(min(a,b),min(c,d))),hi(max(max(a,b),max(c,d)))};
}
I inv(I u){
    if(!(u.a>0.||u.b<0.))throw Invalid{};
    return {lo(1./u.b),hi(1./u.a)};
}
I operator/(I u,I v){return u*inv(v);}
I root(I x){if(!(x.a>0.))throw Invalid{}; return {lo(sqrt(x.a)),hi(sqrt(x.b))};}
I narrow(I x,I y) {
    I z(max(x.a,y.a),min(x.b,y.b));
    if(!(z.a<=z.b))throw Invalid{};
    return z;
}
struct J {
    I c,v,g0[D],g[D],h[K];
    J(I x=0.):c(x),v(x){}
};
constexpr int index(int i,int j){return i>=j ? (i*(i+1))/2+j : (j*(j+1))/2+i;}
void tighten(J &r){
    double b=0.;
    for(int i=0;i<D;++i){
        double e=0.;
        for(int j=0;j<D;++j)e=hi(e+hi(widths[j]*r.h[index(i,j)].mag()));
        r.g[i]=narrow(r.g[i],r.g0[i]+I(-e,e));
        b=hi(b+hi(widths[i]*r.g[i].mag()));
    }
    r.v=narrow(r.v,r.c+I(-b,b));
}
J operator+(const J &x,const J &y){
    J z(x.c+y.c);z.v=x.v+y.v;
    for(int i=0;i<D;i++){z.g[i]=x.g[i]+y.g[i];z.g0[i]=x.g0[i]+y.g0[i];}
    for(int l=0;l<K;l++)z.h[l]=x.h[l]+y.h[l];
    return z;
}
J operator-(const J &x,const J &y){
    J z(x.c-y.c);z.v=x.v-y.v;
    for(int i=0;i<D;i++){z.g[i]=x.g[i]-y.g[i];z.g0[i]=x.g0[i]-y.g0[i];}
    for(int l=0;l<K;l++)z.h[l]=x.h[l]-y.h[l];
    tighten(z);
    return z;
}
J operator*(I x,const J &y){
    J z(x*y.c);z.v=x*y.v;
    for(int i=0;i<D;i++){z.g[i]=x*y.g[i];z.g0[i]=x*y.g0[i];}
    for(int l=0;l<K;l++)z.h[l]=x*y.h[l];
    return z;
}
J operator*(const J &x,I y){return y*x;}
J operator*(const J &x,const J &y){
    J z(x.c*y.c);z.v=x.v*y.v;
    for(int i=0;i<D;i++){
        z.g0[i]=x.g0[i]*y.c+y.g0[i]*x.c;
        z.g[i]=x.g[i]*y.v+y.g[i]*x.v;
        for(int j=0;j<=i;j++){
            int k=index(i,j);
            z.h[k]=x.h[k]*y.v+y.h[k]*x.v+x.g[i]*y.g[j]+x.g[j]*y.g[i];
        }
    }
    tighten(z);
    return z;
}
J unary(const J &x,I c,I v,I d0,I d,I d2) {
    J z(c);z.v=v;
    for(int i=0;i<D;i++){
        z.g0[i]=d0*x.g0[i];z.g[i]=d*x.g[i];
        for(int j=0;j<=i;j++){int l=index(i,j);z.h[l]=d*x.h[l]+d2*x.g[i]*x.g[j];}
    }
    tighten(z);
    return z;
}
J inv(const J &x){
    I a=inv(x.c),b=inv(x.v);
    return unary(x,a,b,-a*a,-b*b,2.*b*b*b);
}
J root(const J &x){
    I a=root(x.c),b=root(x.v);
    return unary(x,a,b,.5/a,.5/b,-.25/(b*b*b));
}
J operator/(const J &x,const J &y){return x*inv(y);}
J variable(I center,int k,const double*frame){
    J t(center);
    for(int j=0;j<D;j++){
        double v=frame[k*D+j];
        t.g[j]=t.g0[j]=I(v);
        t.v=t.v+I(-widths[j],widths[j])*v;
    }
    tighten(t);
    return t;
}
struct XY {J x,y;};
struct Camera {
    J c[4],d[4];I ng[3][5],f0;
    void init(const double*spec,const double*n,const double*frame){
        I A(1.),C(0.);J a(1.),v(0.);
        for(int k=0;k<3;k++){
            ng[k][0]=ng[k][2]=ng[k][4]=I(1.);ng[k][1]=I(n[k]);ng[k][3]=I(n[k+3]);
        }
        for(int j=0;j<3;j++){
            I m=ng[1][j+1],dn=m-ng[1][j];
            c[j]=variable(inv(I(spec[j])),j,frame);
            d[j]=variable(I(spec[4+j]),j+3,frame);
            C=C-dn*A*c[j].c;
            A=A+C*(d[j].c/m);
            v=v-dn*a*c[j];
            a=a+v*d[j]*inv(m);
        }
        I dn=ng[1][4]-ng[1][3];
        f0=inv(dn*A/I(spec[3])-C);
        J f=variable(f0,7,frame);
        c[3]=(v+inv(f))/(a*dn);
        d[3]=a*f+variable(I(spec[7])-A*f0,6,frame);
    }
    XY ray(I px,I py,I sa,I ca,int k){
        J X(px),Y(py),l(0.),m(sa),w(ca);
        const J one(1.);
        for(int j=0;j<4;j++){
            I eta=ng[k][j]/ng[k][j+1];
            J B=w-c[j]*(X*l+Y*m),rho=X*X+Y*Y;
            if(B.v.a<=0.)throw Invalid{};
            J inc=root(B*B-c[j]*c[j]*rho);
            J L=c[j]*rho/(B+inc),x=X+l*L,y=Y+m*L,h=w*L;
            J K0=root(one-eta*eta*(one-inc*inc))-eta*inc;
            l=eta*l-K0*c[j]*x;
            m=eta*m-K0*c[j]*y;
            w=eta*w+K0*(one-c[j]*h);
            if(w.v.a<=0.)throw Invalid{};
            J t=(d[j]-h)/w;
            X=x+l*t;Y=y+m*t;
        }
        return {X,Y};
    }
};
}
extern "C" int certify(const double*spec,const double*n,const double*frame,
    const double*extent,const double*directions,const double*nodes,int N,double*result){
    try{
        for(int j=0;j<D;j++)widths[j]=extent[j];
        Camera optic;optic.init(spec,n,frame);
        J score(0.);
        vector<XY> rays(N*3);
        for(int j=0;j<3;j++){
            const double*dir=directions+4*j;
            I sa(dir[0],dir[1]),ca(dir[2],dir[3]);
            J cx(0.),cy(0.);
            for(int k=0;k<3;k++)for(int p=0;p<N;p++){
                const double*t=nodes+3*p;
                auto&v=rays[k*N+p];
                v=optic.ray(I(6.25)*I(t[0]),I(6.25)*I(t[1]),sa,ca,k);
                cx=cx+I(t[2])*v.x;cy=cy+I(t[2])*v.y;
            }
            cx=cx*inv(I(3.));cy=cy*inv(I(3.));
            for(int k=0;k<3;k++)for(int p=0;p<N;p++){
                auto&v=rays[k*N+p];
                J x=v.x-cx,y=v.y-cy;
                score=score+I(nodes[3*p+2])*(x*x+y*y);
            }
        }
        score=score*(I(2500.)/I(9.));
        int pos=0;auto put=[&](I v){result[pos++]=v.a;result[pos++]=v.b;};
        put(optic.f0);put(score.c);put(score.v);
        for(int i=0;i<D;i++)put(score.g0[i]);
        for(int i=0;i<D;i++)put(score.g[i]);
        for(int i=0;i<D;i++)for(int j=0;j<D;j++)put(score.h[index(i,j)]);
        return pos;
    }catch(Invalid&){return 0;}
}
