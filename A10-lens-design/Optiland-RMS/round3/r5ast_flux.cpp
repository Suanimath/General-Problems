// Tangent-plane symplectic area in the projected finite pupil.
// Use q4's prepared optical state and f4_kkt's stop elimination.
#ifndef FAST
#define FAST
#endif
#include "f4_kkt.cpp"
template<int L> static int projected(const double* s,const double* jac,int stop,int glue,double angle,
                                    int wave,int count,const double* grid,double* dest) {
    using J=Jet<L+2>;
    const double a=angle*acos(-1.)/180.,si=sin(a),co=cos(a);
    J curve[12],thickness[12];
    double ratio[12],index[12];
    auto variable=[&](int i) {
        J p(s[i]);
        for(int j=0;j<L;++j) p.d[j]=jac[(j+1)*45+i+1];
        return p;
    };
    for(int i=0;i<12;++i) {
        curve[i]=variable(i);
        thickness[i]=variable(i+12);
        double n=s[24+(i/2)*3+wave];
        index[i]=(i%2)?1.:n;
        if(glue && i==7)index[i]=s[36+wave];
        ratio[i]=(i?index[i-1]:1.)/index[i];
    }
    J stop_radius=variable(42);
    struct Acc { J xx,yy,px,py,y,v; };
    Acc M[12]{};
    J vv,uu,v1;
    double weight=0.;
    for(int k=0;k<count;++k) {
        double px=grid[k*3],py=grid[k*3+1],w=grid[k*3+2];
        if(w<=0.) continue;
        weight+=w;
        J tx=stop_radius*px,ty=stop_radius*py;
        double x=tx.v/s[45],y=(ty.v-s[46]*tan(a))/s[45];
        bool aimed=false;
        for(int j=0;j<14;++j) {
            Ray<2> ray{B(x,0),B(y,1),B(0),B(si),B(co)};
            for(int i=0;i<=stop;++i)
                ray.forward(B(curve[i].v),B(thickness[i].v),ratio[i],nullptr,nullptr,nullptr,i==stop);
            B f=ray.x-tx.v,h=ray.y-ty.v;
            if(max(abs(f.v),abs(h.v))<1.e-13){aimed=true;break;}
            double det=f.d[0]*h.d[1]-f.d[1]*h.d[0];
            if(!isfinite(det)||abs(det)<1.e-10)return -1;
            x-=(f.v*h.d[1]-h.v*f.d[1])/det;
            y-=(h.v*f.d[0]-f.v*h.d[0])/det;
        }
        if(!aimed)return -2;
        Ray<L+2> ray{J(x,L),J(y,L+1),J(0),J(si),J(co)};
        J fx,fy;
        struct State {J x,y,u,v;};
        State z[12];
        for(int i=0;i<12;++i) {
            ray.forward(curve[i],thickness[i],ratio[i],nullptr,i==stop?&fx:nullptr,i==stop?&fy:nullptr,false);
            z[i]={ray.x,ray.y,ray.u/ray.w,ray.v/ray.w};
        }
        fx=fx-tx; fy=fy-ty;
        double det=fx.d[L]*fy.d[L+1]-fx.d[L+1]*fy.d[L];
        if(!isfinite(det)||abs(det)<1.e-10)return -3;
        auto apply=[&](J& q) {
            double c=(q.d[L]*fy.d[L+1]-q.d[L+1]*fy.d[L])/det;
            double d=(q.d[L+1]*fx.d[L]-q.d[L]*fx.d[L+1])/det;
            for(int i=0;i<L;++i)q.d[i]-=c*fx.d[i]+d*fy.d[i];
        };
        for(auto &q:z){apply(q.x);apply(q.y);apply(q.u);apply(q.v);}
        auto X=z[11].u*w, Y=z[11].v*w;
        uu=uu+z[11].u*X;
        vv=vv+z[11].v*Y;
        v1=v1+Y;
        for(int i=0;i<12;++i) {
            auto& p=M[i]; const auto& d=z[i];
            p.xx=p.xx+d.x*X; p.yy=p.yy+d.y*Y;
            p.px=p.px+d.u*X; p.py=p.py+d.v*Y;
            p.y=p.y+d.y*w; p.v=p.v+d.v*w;
        }
    }
    J mean=v1/weight;
    J denom=uu*(vv-v1*mean);
    if(!(denom.v>1.e-18))return -4;
    for(int i=0;i<12;++i) {
        auto& p=M[i];
        J value=((p.yy-p.y*mean)*p.px-(p.py-p.v*mean)*p.xx)*(1000.*index[i])/denom;
        if(!isfinite(value.v))return -5;
        *dest++=value.v;
        for(int j=0;j<L;++j)*dest++=value.d[j];
    }
    return 0;
}

extern "C" int flux(const double* s,const double* jac,int stop,int glue,double angle,int wave,
                    int count,const double* grid,int derivatives,double* dest) {
    if(stop<0||stop>=12||wave<0||wave>2)return -10;
    if(derivatives) return projected<25>(s,jac,stop,glue,angle,wave,count,grid,dest);
    return projected<0>(s,jac,stop,glue,angle,wave,count,grid,dest);
}
