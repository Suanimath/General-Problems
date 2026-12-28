// Uniform scaling around one actual prescription, with exact fixed EPD.
// Enclose the real benchmark's score derivative for arbitrary refocus.
#include "r2_enclose.cpp"
namespace homothetic {
constexpr int K=6;
struct T {
    I a[K+1];
    T(I x=I(0.)){a[0]=x;}
};
T operator+(const T&x,const T&y){
    T r;for(int j=0;j<=K;j++)r.a[j]=x.a[j]+y.a[j];return r;
}
T operator-(const T&x,const T&y){
    T r;for(int j=0;j<=K;j++)r.a[j]=x.a[j]-y.a[j];return r;
}
T operator*(const T&x,const T&y){
    T r;for(int j=0;j<=K;j++)for(int k=0;k<=j;k++)
        r.a[j]=r.a[j]+x.a[k]*y.a[j-k];return r;
}
T operator*(I x,const T&y){
    T r;for(int j=0;j<=K;j++)r.a[j]=x*y.a[j];return r;
}
T divide(const T&x,const T&y){
    T r;I h=inv(y.a[0]);
    for(int j=0;j<=K;j++){
        I z=x.a[j];for(int k=1;k<=j;k++)z=z-r.a[j-k]*y.a[k];
        r.a[j]=z*h;
    }
    return r;
}
T sqrtjet(const T&x){
    T r;r.a[0]=root(x.a[0]);I h=I(.5)/r.a[0];
    for(int j=1;j<=K;j++){
        I z=x.a[j];for(int k=1;k<j;k++)z=z-r.a[j-k]*r.a[k];
        r.a[j]=z*h;
    }
    return r;
}
struct Trace {
    T x,y,l,m;
};
struct System {
    I c[4],t[4],indices[3][5];
    bool last_only=false;
    I dcur;
    const double *nodes,*ang;
    int count;
    void init(const double*spec,const double*G,const double*a,const double*p,int len){
        nodes=p;ang=a;count=len;
        for(int j=0;j<4;j++){c[j]=inv(I(spec[j]));t[j]=I(spec[j+4]);}
        for(int k=0;k<3;k++){
            indices[k][0]=indices[k][2]=indices[k][4]=I(1.);
            indices[k][1]=I(G[k]);indices[k][3]=I(G[k+3]);
        }
    }
    void last_cap(const double*x){
        last_only=true;
        I a(1.),v(0.);
        for(int j=0;j<3;j++){
            c[j]=I(x[2*j],x[2*j+1]);
            t[j]=I(x[2*j+6],x[2*j+7]);
            I m=indices[1][j+1];
            v=v-(m-indices[1][j])*a*c[j];a=a+t[j]*v/m;
        }
        I d=(I(1.)-indices[1][3])*a;
        dcur=inv(I(100.))/d;
        c[3]=(v+inv(I(100.)))/d;
        t[3]=I(100.)*a;
    }
    Trace trace(const T&u,I sa,I ca,int k,int p)const{
        const double *q=nodes+3*p;
        T pupil=last_only?T(I(1.)):u;
        T X=I(6.25)*I(q[0])*pupil,Y=I(6.25)*I(q[1])*pupil;
        T l,m(sa),w(ca),one(I(1.));
        for(int j=0;j<4;j++){
            I eta=indices[k][j]/indices[k][j+1];
            bool last=last_only&&j==3;
            T cur(c[j]);
            if(last)cur=cur+dcur*u;
            T B=w-(last?cur*(X*l+Y*m):c[j]*(X*l+Y*m)),rho=X*X+Y*Y;
            if(B.a[0].a<=0.)throw Invalid{};
            T cos2=B*B-(last?(cur*cur)*rho:(c[j]*c[j])*rho);
            T inc=sqrtjet(cos2);
            T L=divide(last?cur*rho:c[j]*rho,B+inc),x=X+l*L,y=Y+m*L,h=w*L;
            T K0=sqrtjet(one-(eta*eta)*(one-cos2))-eta*inc;
            l=eta*l-(last?cur*(K0*x):c[j]*(K0*x));
            m=eta*m-(last?cur*(K0*y):c[j]*(K0*y));
            T z=one-(last?cur*h:c[j]*h);
            w=eta*w+K0*z;
            if(w.a[0].a<=0.||z.a[0].a<=0.)throw Invalid{};
            T d=divide(T(t[j])-h,w);
            X=x+l*d;Y=y+m*d;
        }
        return {X,Y,divide(l,w),divide(m,w)};
    }
    void moments(I domain,T*result)const{
        T u(domain);u.a[1]=I(1.);
        T A,B,C;
        vector<Trace> cells(count*3);
        for(int j=0;j<3;j++){
            const double*p=ang+4*j;
            I sa(p[0],p[1]),ca(p[2],p[3]);
            T cx,cy,cl,cm;
            for(int k=0;k<3;k++)for(int i=0;i<count;i++){
                I w(nodes[3*i+2]);
                auto &r=cells[k*count+i];
                r=trace(u,sa,ca,k,i);
                cx=cx+w*r.x;cy=cy+w*r.y;cl=cl+w*r.l;cm=cm+w*r.m;
            }
            I a=inv(I(3.));
            cx=a*cx;cy=a*cy;cl=a*cl;cm=a*cm;
            for(int k=0;k<3;k++)for(int i=0;i<count;i++){
                auto&r=cells[k*count+i];I w(nodes[3*i+2]);
                T x=r.x-cx,y=r.y-cy,l=r.l-cl,m=r.m-cm;
                A=A+w*(x*x+y*y);
                B=B+w*(x*l+y*m);
                C=C+w*(l*l+m*m);
            }
        }
        result[0]=A;result[1]=B;result[2]=C;
    }
};
}
extern "C" int lastmoments(const double*coords,const double*glass,const double*ang,const double*nodes,
                           int count,const double*domain,double*out){
    using namespace homothetic;
    try{
        System sys;
        double spec[8]={1.,1.,1.,1.,1.,1.,1.,1.};
        sys.init(spec,glass,ang,nodes,count);
        sys.last_cap(coords);
        T m[3];sys.moments(I(domain[0],domain[1]),m);
        int z=0;
        for(const T &x:m)for(const I&v:x.a){
            out[z++]=v.a;out[z++]=v.b;
        }
        return z;
    }catch(Invalid&){return 0;}
}
extern "C" int moments(const double*spec,const double*glass,const double*ang,const double*nodes,
                       int count,const double*domain,double*out){
    using namespace homothetic;
    try{
        System sys;
        sys.init(spec,glass,ang,nodes,count);
        T m[3];
        sys.moments(I(domain[0],domain[1]),m);
        int z=0;
        for(const T &x:m)for(const I&v:x.a){
             out[z++]=v.a;out[z++]=v.b;
        }
        return z;
    }catch(Invalid&){return 0;}
}
