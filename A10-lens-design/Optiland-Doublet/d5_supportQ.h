// Exact degree-two terms and a separate remainder on a 7-cube.
#include "r2_enclose.cpp"
namespace qsupport {
constexpr int nvar=7,terms=nvar*(nvar+1)/2;
I sq(I x){
    I y=x*x;
    if(x.a<=0. && x.b>=0.)y.a=0.;
    return y;
}
struct Aff {
    I c,a[nvar],h[terms],r;
    Aff(I v=0.):c(v){}
    I lin()const{
        double s=0.;
        for(auto &z:a)s=hi(s+z.mag());
        return I(-s,s);
    }
    I quad()const{
        double s=0.;I d;
        for(int i=0;i<nvar;i++)for(int j=0;j<=i;j++){
            auto z=h[index(i,j)];
            if(i==j)d=d+I(min(0.,z.a),max(0.,z.b));
            else s=hi(s+z.mag());
        }
        return d+I(-s,s);
    }
    I dev()const{return lin()+quad()+r;}
    I range()const{return c+dev();}
};
Aff var(I x,int j,double w){
    Aff z(x);z.a[j]=I(w);return z;
}
Aff operator+(const Aff& x,const Aff& y){
    Aff z(x.c+y.c);z.r=x.r+y.r;
    for(int j=0;j<nvar;j++)z.a[j]=x.a[j]+y.a[j];
    for(int j=0;j<terms;j++)z.h[j]=x.h[j]+y.h[j];
    return z;
}
Aff operator-(const Aff& x,const Aff& y){
    Aff z(x.c-y.c);z.r=x.r-y.r;
    for(int j=0;j<nvar;j++)z.a[j]=x.a[j]-y.a[j];
    for(int j=0;j<terms;j++)z.h[j]=x.h[j]-y.h[j];
    return z;
}
Aff operator*(I k,const Aff& x){
    Aff z(k*x.c);z.r=k*x.r;
    for(int j=0;j<nvar;j++)z.a[j]=k*x.a[j];
    for(int j=0;j<terms;j++)z.h[j]=k*x.h[j];
    return z;
}
Aff operator*(const Aff& x,const Aff& y){
    Aff z(x.c*y.c);
    for(int i=0;i<nvar;i++) {
        z.a[i]=x.c*y.a[i]+y.c*x.a[i];
        for(int j=0;j<=i;j++){
            int l=index(i,j);
            z.h[l]=x.c*y.h[l]+y.c*x.h[l]+x.a[i]*y.a[j];
            if(i!=j)z.h[l]=z.h[l]+x.a[j]*y.a[i];
        }
    }
    I a=x.quad()+x.r,b=y.quad()+y.r;
    z.r=x.c*y.r+y.c*x.r+a*y.lin()+b*x.lin()+a*b;
    return z;
}
Aff compose(const Aff& x,I c,I d,I e,I g){
    Aff z(c);
    for(int i=0;i<nvar;i++){
        z.a[i]=d*x.a[i];
        for(int j=0;j<=i;j++){
            int l=index(i,j);
            z.h[l]=d*x.h[l]+(i==j?e:I(2.)*e)*x.a[i]*x.a[j];
        }
    }
    I a=x.quad()+x.r,v=x.lin(),b=v+a;
    z.r=d*x.r+e*a*(I(2.)*v+a)+g*b*sq(b);
    return z;
}
Aff square(const Aff& x){return compose(x,sq(x.c),2.*x.c,1.,0.);}
Aff reciprocal(const Aff& x){
    I v=inv(x.c),u=inv(x.range());
    return compose(x,v,-sq(v),sq(v)*v,-sq(sq(u)));
}
Aff sqrtbox(const Aff& x){
    I s=root(x.c),v=root(x.range());
    return compose(x,s,I(.5)/s,I(-.125)/(sq(s)*s),I(.0625)/(sq(sq(v))*v));
}

