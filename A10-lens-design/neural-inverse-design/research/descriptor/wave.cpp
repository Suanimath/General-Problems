// Independent Cartesian ray path and differential wrt entrance pupil coordinates.
// Lengths and wavelength in mm. Directions are unit vectors, not optical momenta.
#include <cmath>
#include <algorithm>
#include <array>
namespace {
struct D {
    double v,x,y;
    D(double v_=0.,double x_=0.,double y_=0.):v(v_),x(x_),y(y_){}
};
inline D operator+(D a,D b){return D(a.v+b.v,a.x+b.x,a.y+b.y);}
inline D operator-(D a,D b){return D(a.v-b.v,a.x-b.x,a.y-b.y);}
inline D operator*(D a,D b){return D(a.v*b.v,a.v*b.x+a.x*b.v,a.v*b.y+a.y*b.v);}
inline D operator/(D a,D b){
    double v=a.v/b.v;
    return D(v,(a.x-v*b.x)/b.v,(a.y-v*b.y)/b.v);
}
inline D root(D a){
    double s=std::sqrt(a.v);
    return D(s,.5*a.x/s,.5*a.y/s);
}
struct Ray{D x,y,u,v,opd,sx,sy;double stop2,det,forward,unit;};
inline int run(const double* a,double p,double q,Ray& out,bool stop_only=false) {
    D x(a[0]*p,a[0],0.),y(a[0]*q-a[1]*a[2]/a[3],0.,a[0]),z=0.;
    D u=0.,v=a[2],w=a[3];double n=1.;
    D phase=y*v;
    out.forward=1.e8;out.unit=0.;
    for(int i=0;i<11;++i){
        const double c=a[5+i],d=a[16+i],b=a[27+i];
        // Smaller algebraic root for the vertex cap, rationalized at c=0.
        D B=w-c*(x*u+y*v+z*w);
        D C=c*(x*x+y*y+z*z)-2.*z;
        D disc=B*B-c*C;
        if(!(disc.v>0.))return 10+i;
        // B can be negative at the preceding vertex for a large negative
        // curvature. Use the same, near-vertex root without cancellation.
        D len=B.v>=0.?C/(B+root(disc)):(B-root(disc))/c;
        if(i)out.forward=std::min(out.forward,len.v*w.v);
        x=x+len*u;y=y+len*v;z=z+len*w;
        phase=phase+n*len;
        if(i==5){
            out.sx=x;out.sy=y;out.stop2=x.v*x.v+y.v*y.v;
            if(stop_only)return 0;
        }
        D ax=(-c)*x,ay=(-c)*y,az=1.-c*z;
        D dot=ax*u+ay*v+az*w;
        if(!(dot.v>0.&&az.v>0.))return 30+i;
        const double eta=n/b;
        D sq=1.-eta*eta*(1.-dot*dot);
        if(!(sq.v>0.))return 50+i;
        D h=root(sq)-eta*dot;
        u=eta*u+h*ax;v=eta*v+h*ay;w=eta*w+h*az;
        out.unit=std::max(out.unit,std::abs(u.v*u.v+v.v*v.v+w.v*w.v-1.));
        if(!(w.v>0.))return 70+i;
        n=b;z=z-d;
    }
    out.forward=std::min(out.forward,-z.v);
    D tail=(0.-z)/w;
    x=x+u*tail;y=y+v*tail;
    out.opd=phase+tail-u*x-v*(y-a[4]); // phase referred to (0,y_ref) at fixed z
    out.x=x;out.y=y;out.u=u;out.v=v;out.det=u.x*v.y-u.y*v.x;
    if(!(out.det>1.e-9&&std::isfinite(out.opd.v)))return 99;
    return 0;
}
inline void write(const Ray& r,double* o){
    double z[]={r.x.v,r.y.v,r.u.v,r.v.v,r.opd.v,r.stop2,r.u.x,r.u.y,r.v.x,r.v.y,
                r.opd.x,r.opd.y,r.det,r.forward,r.unit};
    std::copy(z,z+15,o);
}
} // namespace
extern "C" int wave_scan(const double* a,int count,const double* xy,double* out) {
    for(int i=0;i<count;++i){
        Ray r;int err=run(a,xy[2*i],xy[2*i+1],r);
        if(err)return err;
        write(r,out+i*15);
    }
    return 0;
}
// For every sampled p, solve s(p')=s(p)+shift. Outside points receive zero weight.
// Return the optical path difference, half-density factor and second stop radius^2.
extern "C" int wave_pair(const double* a,int count,const double* xy,const double* source,
                         double du,double dv,double* out) {
    for(int i=0;i<count;++i) {
        double p=xy[2*i],q=xy[2*i+1];const double* b=source+15*i;
        double* o=out+3*i;o[0]=o[1]=o[2]=0.;
        double e=du,f=dv,u=b[2]+du,v=b[3]+dv;
        double ux=b[6],uy=b[7],vx=b[8],vy=b[9],det=b[12];
        Ray r;
        for(int j=0;j<10;++j){
            p+=(vy*e-uy*f)/det;q+=(ux*f-vx*e)/det;
            if(p*p+q*q>1.68*1.68)break;
            int err=run(a,p,q,r);
            if(err){
                if(p*p+q*q>1.08*1.08)break;
                return err;
            }
            e=u-r.u.v;f=v-r.v.v;
            if(e*e+f*f<1.e-24){
                if(p*p+q*q<=1.+1.e-14){
                    o[0]=r.opd.v-b[4];o[1]=std::sqrt(b[12]/r.det);o[2]=r.stop2;
                }
                break;
            }
            if(j==9)return 100;
            ux=r.u.x;uy=r.u.y;vx=r.v.x;vy=r.v.y;det=r.det;
        }
    }
    return 0;
}

#include "aim.hpp"
