// Independent unit-direction trace with 2x2 physical-stop aiming derivatives.
// Arguments use a seven-surface list including the plane stop at zero-based index 4.
#include <algorithm>
#include <cmath>
#include <limits>

namespace {
struct RayD {
    double v,x,y;
    RayD(double v=0.,double x=0.,double y=0.):v(v),x(x),y(y){}
};
RayD operator+(RayD a,RayD b){return {a.v+b.v,a.x+b.x,a.y+b.y};}
RayD operator-(RayD a,RayD b){return {a.v-b.v,a.x-b.x,a.y-b.y};}
RayD operator*(RayD a,RayD b){return {a.v*b.v,a.v*b.x+a.x*b.v,a.v*b.y+a.y*b.v};}
RayD operator/(RayD a,RayD b){
    const double c=a.v/b.v;
    return {c,(a.x-c*b.x)/b.v,(a.y-c*b.y)/b.v};
}
RayD root(RayD a){
    double b=std::sqrt(a.v);
    return {b,a.x/(2*b),a.y/(2*b)};
}
struct Path {
    RayD x,y,k,l,m;
    double smallest=1.e20;
    double radius[7]={};
    double stop[2]={};
    double first[2]={};
    Path(double vx,double vy,double h):x(vx,1.,0.),y(vy,0.,1.),k(0.),l(std::sin(h)),m(std::cos(h)){
        first[0]=vx;first[1]=vy;
    }
    int go(const double*c,const double*t,const double*n,bool prefix){
        double prev=0.;
        for(int j=0;j<(prefix?4:7);j++){
            double b=c[j],g=n[j]/n[j+1];
            RayD a=m-b*(x*k+y*l);
            RayD s=x*x+y*y;
            RayD D=a*a-(b*b)*s;
            if(!(D.v>0.&&a.v>0.))return 1;
            RayD normal_dot=root(D);
            RayD distance=b*s/(a+normal_dot);
            RayD h=x+distance*k,w=y+distance*l,z=distance*m;
            if(!(b*z.v<1.))return 2;
            if(j>0)smallest=std::min(smallest,z.v-prev);
            if(j==4){stop[0]=h.v;stop[1]=w.v;}
            radius[j]=std::hypot(h.v,w.v);
            RayD q=1.-g*g*(1.-D);
            if(!(q.v>0.))return 3;
            RayD change=(1.-g*g)/(root(q)+g*normal_dot);
            k=g*k-b*h*change;l=g*l-b*w*change;m=g*m+(1.-b*z)*change;
            if(!(m.v>0.))return 4;
            RayD step=(t[j]-z)/m;
            x=h+step*k;y=w+step*l;
            prev=z.v-t[j];
        }
        if(!prefix)smallest=std::min(smallest,-prev);
        if(!std::isfinite(x.v)||!std::isfinite(y.v))return 5;
        return 0;
    }
};
} // namespace

// C19 also requests the two image derivatives already present in Path.
// The C12 public entry keeps its original stride and outputs.
#ifdef STORE_IMAGE_JACOBIAN
constexpr int stride=26;
#define AIM_NAME physical26
#else
constexpr int stride=22;
#define AIM_NAME physical
#endif
// rows of normalized stop coordinates. h in radians. Output has one row per ray:
// status, image x,y, Jacobian determinant, min dz, aiming error, iterations,
// entry x,y, radii[7], stop x,y, Jacobian a,b,c,d.  Status 8 flags backward travel.
extern "C" void AIM_NAME(const double*c,const double*t,const double*n,double h,double aperture,
                         const double*uv,int count,double*out){
    double a=1,b=0,p=0,q=1;
    for(int i=0;i<4;i++){
        double power=c[i]*(n[i+1]-n[i]);
        p-=power*a;q-=power*b;
        a+=t[i]*p/n[i+1];b+=t[i]*q/n[i+1];
    }
    for(int i=0;i<count;i++){
        double* res=out+stride*i; res[0]=7.;
        double u=aperture*uv[i*2],v=aperture*uv[i*2+1];
        double x=u/a,y=(v-b*std::tan(h))/a;
        for(int it=0;it<16;it++){
            Path m(x,y,h);
            int st=m.go(c,t,n,true);
            if(st){res[0]=st;break;}
            double det=m.x.x*m.y.y-m.x.y*m.y.x;
            if(!(det>1.e-10)){res[0]=6;break;}
            double ex=m.x.v-u,ey=m.y.v-v;
            if(std::hypot(ex,ey)<1.e-11){
                Path z(x,y,h);
                st=z.go(c,t,n,false);
                if(st){res[0]=st;break;}
                res[0]=(z.smallest>0.?0.:8.);
                res[1]=z.x.v;res[2]=z.y.v;res[3]=det;res[4]=z.smallest;
                res[5]=std::hypot(z.stop[0]-u,z.stop[1]-v);res[6]=it;
                res[7]=x;res[8]=y;
                std::copy(z.radius,z.radius+7,res+9);
                res[16]=z.stop[0];res[17]=z.stop[1];
                res[18]=m.x.x;res[19]=m.x.y;res[20]=m.y.x;res[21]=m.y.y;
#ifdef STORE_IMAGE_JACOBIAN
                res[22]=z.x.x;res[23]=z.x.y;res[24]=z.y.x;res[25]=z.y.y;
#endif
                break;
            }
            x-=(ex*m.y.y-ey*m.x.y)/det;
            y-=(ey*m.x.x-ex*m.y.x)/det;
        }
    }
}
