// Taylor jets along a rational curve of exactly fixed paraxial responses.
// A common, freely chosen sensor plane is eliminated after forming moments.
#include "r3_scale.cpp"
namespace single {
using homothetic::T;
using homothetic::Trace;
using homothetic::sqrtjet;
using homothetic::divide;
constexpr int width=8;
struct Leaf{
    T c[4],d[4];
    T poly(const double*p,const T&x){
        T a;
        for(int j=width-1;j>=0;j--)a=a*x+T(I(p[2*j],p[2*j+1]));
        return a;
    }
    void init(const double*coef,const T&x){
        for(int j=0;j<8;j++){
            const double *p=coef+4*width*j;
            T t=divide(poly(p,x),poly(p+2*width,x));
            if(j<4)c[j]=t;else d[j-4]=t;
        }
    }
    Trace ray(I X0,I Y0,I sa,I ca,const double*G,int k)const{
        T X(X0),Y(Y0),l,m(sa),w(ca),one(I(1.));
        for(int j=0;j<4;j++){
            I eta=j==0?inv(I(G[k])):(j==1?I(G[k]):(j==2?inv(I(G[3+k])):I(G[3+k])));
            T B=w-c[j]*(X*l+Y*m),rho=X*X+Y*Y;
            if(B.a[0].a<=0.)throw Invalid{};
            T cos2=B*B-c[j]*c[j]*rho,inc=sqrtjet(cos2);
            T L=divide(c[j]*rho,B+inc),x=X+l*L,y=Y+m*L,h=w*L;
            T K0=sqrtjet(one-(eta*eta)*(one-cos2))-eta*inc;
            l=eta*l-K0*c[j]*x;
            m=eta*m-K0*c[j]*y;
            T z=one-c[j]*h;
            w=eta*w+K0*z;
            if(w.a[0].a<=0.||z.a[0].a<=0.)throw Invalid{};
            T a=divide(d[j]-h,w);
            X=x+l*a;Y=y+m*a;
        }
        return {X,Y,divide(l,w),divide(m,w)};
    }
    void eval(const double*glass,const double*ang,const double*nodes,int count,T*out)const{
        vector<Trace> cells(count*3);
        T A,B,C;
        for(int j=0;j<3;j++){
            const double*p=ang+4*j;
            I sa(p[0],p[1]),ca(p[2],p[3]);
            T cx,cy,cl,cm;
            I sw;
            for(int k=0;k<3;k++)for(int i=0;i<count;i++){
                const double*q=nodes+3*i;
                I w(q[2]);
                auto&r=cells[k*count+i];
                r=ray(I(6.25)*I(q[0]),I(6.25)*I(q[1]),sa,ca,glass,k);
                cx=cx+w*r.x;cy=cy+w*r.y;cl=cl+w*r.l;cm=cm+w*r.m;sw=sw+w;
            }
            I a=inv(sw);cx=a*cx;cy=a*cy;cl=a*cl;cm=a*cm;
            for(int k=0;k<3;k++)for(int i=0;i<count;i++){
                auto&r=cells[k*count+i];I w(nodes[3*i+2]);
                T x=r.x-cx,y=r.y-cy,l=r.l-cl,m=r.m-cm;
                A=A+w*(x*x+y*y);
                B=B+w*(x*l+y*m);
                C=C+w*(l*l+m*m);
            }
        }
        out[0]=A;out[1]=B;out[2]=C;
        out[3]=A-divide(B*B,C);
    }
};
}
extern "C" int leaf_moments(const double*coef,const double*glass,const double*ang,
                           const double*nodes,int count,const double*domain,double*out){
    try{
        single::Leaf lens;
        homothetic::T x(I(domain[0],domain[1]));
        x.a[1]=I(1.);
        lens.init(coef,x);
        homothetic::T m[4];
        lens.eval(glass,ang,nodes,count,m);
        int z=0;
        for(const auto&t:m)for(const I&v:t.a){
            out[z++]=v.a;out[z++]=v.b;
        }
        return z;
    }catch(Invalid&){return 0;}
}
