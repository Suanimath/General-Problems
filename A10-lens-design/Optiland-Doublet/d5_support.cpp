// Outward affine Taylor enclosures for the two-ray-vector dual bound.
// Reuse only the scalar I arithmetic (incl. nextafter) and exceptions.
#include "r2_enclose.cpp"
namespace support {
constexpr int nvar=7;
I sq(I x) {
    I y=x*x;
    if(x.a<=0. && x.b>=0.)y.a=0.;
    return y;
}
// t ranges in [-1,1]^7. x(t) = c + sum a_i t_i + r(t), r(0)=0.
struct Aff {
    I c,a[nvar],r;
    Aff(I v=0.):c(v){}
    I lin()const{
        double s=0.;
        for(auto &z:a)s=hi(s+z.mag());
        return I(-s,s);
    }
    I dev()const{return lin()+r;}
    I range()const{return c+dev();}
};
Aff var(I x,int j,double w) {
    Aff z(x);z.a[j]=I(w);
    return z;
}
Aff operator+(const Aff& x,const Aff& y){
    Aff z(x.c+y.c);z.r=x.r+y.r;
    for(int j=0;j<nvar;j++)z.a[j]=x.a[j]+y.a[j];
    return z;
}
Aff operator-(const Aff& x,const Aff& y){
    Aff z(x.c-y.c);z.r=x.r-y.r;
    for(int j=0;j<nvar;j++)z.a[j]=x.a[j]-y.a[j];
    return z;
}
Aff operator*(I k,const Aff& x){
    Aff z(k*x.c);z.r=k*x.r;
    for(int j=0;j<nvar;j++)z.a[j]=k*x.a[j];
    return z;
}
Aff operator*(const Aff& x,const Aff& y){
    Aff z(x.c*y.c);
    for(int j=0;j<nvar;j++)z.a[j]=x.c*y.a[j]+y.c*x.a[j];
    z.r=x.c*y.r+y.c*x.r+x.dev()*y.dev();
    return z;
}
Aff square(const Aff& x){
    Aff z(x.c*x.c);
    for(int j=0;j<nvar;j++)z.a[j]=2.*x.c*x.a[j];
    z.r=2.*x.c*x.r+sq(x.dev());
    return z;
}
Aff reciprocal(const Aff& x){
    I v=inv(x.c),b=v*v;
    Aff z(v);
    for(int j=0;j<nvar;j++)z.a[j]=-b*x.a[j];
    z.r=-b*x.r+b*sq(x.dev())*inv(x.range());
    return z;
}
Aff sqrtbox(const Aff& x){
    I s=root(x.c),v=root(x.range()),slope=I(.5)/s;
    Aff z(s);
    for(int j=0;j<nvar;j++)z.a[j]=slope*x.a[j];
    z.r=slope*(x.r-sq(x.dev())/sq(s+v));
    return z;
}
struct Tr {Aff X[2],W[2];};
struct Train {
    Aff c[4],d[4];I n[3][5],cen;
    void init(const double*spec,const double*ng,const double*width) {
        for(int k=0;k<3;k++){
            n[k][0]=n[k][2]=n[k][4]=I(1.);
            n[k][1]=ng[k];n[k][3]=ng[k+3];
        }
        for(int j=0;j<4;j++)c[j]=reciprocal(var(spec[j],j,width[j]));
        for(int j=0;j<3;j++)d[j]=var(spec[4+j],4+j,width[4+j]);
        d[3]=Aff(I(spec[7])); // reference detector, arbitrary
    }
    Tr ray(I px,I py,I sa,I ca,int k)const{
        Aff x(px),y(py),u(0.),v(sa),w(ca),one(1.);
        for(int j=0;j<4;j++){
            I eta=n[k][j]/n[k][j+1];
            auto B=w-c[j]*(x*u+y*v),rho=square(x)+square(y);
            if(!(B.range().a>0.))throw Invalid{};
            auto ci=sqrtbox(square(B)-square(c[j])*rho);
            auto L=c[j]*rho*reciprocal(B+ci),z=w*L;
            x=x+u*L;y=y+v*L;
            auto sc=one-c[j]*z;
            if(!(sc.range().a>0.))throw Invalid{};
            auto p=sqrtbox(one-(eta*eta)*(one-square(ci)))-eta*ci;
            u=eta*u-p*c[j]*x;
            v=eta*v-p*c[j]*y;
            w=eta*w+p*sc;
            if(!(w.range().a>0.))throw Invalid{};
            auto step=(d[j]-z)*reciprocal(w);
            x=x+step*u;y=y+step*v;
        }
        auto iw=reciprocal(w);
        return {{x,y},{u*iw,v*iw}};
    }
};
// With weighted inner products, U and V are the two central vectors
// after field-wise centring. W(x) is the actual sensor derivative.
// Test any design against U - (<U,W>/<V,W>) V. It annihilates both
// unknown sensor shifts and arbitrary, independent per-field means.
extern "C" int d5support(const double*spec,const double*glass,const double*width,
                  const double*directions,const double*nodes,int N,double*out) {
    try{
        Train lens;lens.init(spec,glass,width);
        I vv,uv,uu;Aff ux,uw,vx,vw;
        vector<Tr> rays(3*N);
        for(int j=0;j<3;j++){
            auto dir=directions+4*j;
            I sa(dir[0],dir[1]),ca(dir[2],dir[3]),A[2],B[2],total;
            for(int k=0;k<3;k++)for(int i=0;i<N;i++){
                const double *p=nodes+3*i;
                auto &q=rays[k*N+i];
                q=lens.ray(I(6.25)*I(p[0]),I(6.25)*I(p[1]),sa,ca,k);
                I weight(p[2]);total=total+weight;
                for(int a=0;a<2;a++){
                    A[a]=A[a]+weight*q.X[a].c;
                    B[a]=B[a]+weight*q.W[a].c;
                }
            }
            for(int a=0;a<2;a++){
                A[a]=A[a]/total;B[a]=B[a]/total;
            }
            for(int k=0;k<3;k++)for(int i=0;i<N;i++){
                auto &q=rays[k*N+i];I wt(nodes[3*i+2]);
                for(int a=0;a<2;a++){
                    I u=q.X[a].c-A[a],v=q.W[a].c-B[a];
                    uu=uu+wt*sq(u);vv=vv+wt*sq(v);uv=uv+wt*u*v;
                    auto Z=q.X[a]-Aff(A[a]),W=q.W[a]-Aff(B[a]);
                    ux=ux+(wt*u)*Z;vx=vx+(wt*v)*Z;
                    uw=uw+(wt*u)*W;vw=vw+(wt*v)*W;
                }
            }
        }
        auto b=uw*reciprocal(vw),s=ux-b*vx;
        I den=uu-I(2.)*uv*b.range()+vv*sq(b.range());
        if(!(den.a>0.))throw Invalid{};
        I scale=I(2500.)/I(9.);
        I low=scale*sq(s.range())/den;
        int p=0;
        auto dump=[&](I a){if(!isfinite(a.a)||!isfinite(a.b)||a.a>a.b)throw Invalid{};out[p++]=a.a;out[p++]=a.b;};
        for(I z:{low,scale*uu,uu,uv,vv,b.range(),s.c,s.lin(),s.r,s.range(),den,vw.range()})dump(z);
        for(auto c:s.a)dump(c);
        return p;
    }catch(Invalid&){return 0;}
}
}
