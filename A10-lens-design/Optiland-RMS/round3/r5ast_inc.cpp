// Signed meridional tangential momentum at the E4/E5 interface.
// Reuse the aimed propagation and Jet arithmetic of f4_kkt. The
// actual state S and prepared geometric Jacobian T are from q4_cpu.
#ifndef FAST
#define FAST
#endif
#include "f4_kkt.cpp"

extern "C" int incidence(const double* s,const double* jac,int face,
                         double theta,double py,int wave,int active,double* result){
    if(face<0||face>6||wave<0||wave>2)return -1;
    const double a=theta*(std::acos(-1.)/180.),si=std::sin(a),co=std::cos(a);
    auto ratio=[&](int i){
        double n=s[24+(i/2)*3+wave];
        return (i%2)?n:1./n;
    };
    const double target=s[42]*py;
    double y=(target-s[46]*std::tan(a))/s[45];
    bool ok=false;
    using W=Jet<1>;
    for(int step=0;step<15;step++){
        Ray<1>q{W(0),W(y,0),W(0),W(si),W(co)};
        for(int j=0;j<=face;j++)
            q.forward(W(s[j]),W(s[12+j]),ratio(j),nullptr,nullptr,nullptr,j==face);
        if(!std::isfinite(q.y.v)||!std::isfinite(q.y.d[0])||fabs(q.y.d[0])<1.e-10)return -2;
        if(fabs(q.y.v-target)<2.e-13){ok=true;break;}
        y-=(q.y.v-target)/q.y.d[0];
    }
    if(!ok)return -3;
    using R=Jet<26>;
    auto param=[&](int i){
        R v(s[i]);
        if(active)for(int j=0;j<25;j++) v.d[j]=jac[(j+1)*45+i+1];
        return v;
    };
    Ray<26>q{R(0),R(y,25),R(0),R(si),R(co)};
    R f,fx;
    for(int j=0;j<7;j++) q.forward(param(j),param(12+j),ratio(j),nullptr,j==face?&fx:nullptr,j==face?&f:nullptr,false);
    f=f-param(42)*py;
    R inc=(q.v+param(7)*q.y*q.w)*s[33+wave];
    if(!std::isfinite(inc.v)||!std::isfinite(f.d[25])||fabs(f.d[25])<1.e-10)return -4;
    result[0]=inc.v;
    for(int j=0;j<25;j++)result[j+1]=inc.d[j]-inc.d[25]*f.d[j]/f.d[25];
    result[26]=q.y.v;result[27]=q.v.v;result[28]=q.w.v;
    result[29]=f.v;
    return 0;
}
