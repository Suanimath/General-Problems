// Tangential optical momentum at a shared (spherical) aperture stop.
// Independent front and rear shooting problems, using the actual 3D normals.
// No sample is vignetted, dropped or reweighted on a failed iteration.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>

namespace m5 {
using U=uint64_t;
struct V{
    double x,y,z;
    V operator+(V b)const{return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b)const{return {x-b.x,y-b.y,z-b.z};}
    V operator*(double a)const{return {a*x,a*y,a*z};}
    double dot(V b)const{return x*b.x+y*b.y+z*b.z;}
};
struct D{V x,u;};
static inline bool inv(double a,double b,double c,double d,double x,double y,double& p,double& q){
    double det=a*d-b*c;if(!(std::abs(det)>1e-13))return false;
    p=(d*x-b*y)/det;q=(a*y-c*x)/det;
    return std::isfinite(p)&&std::isfinite(q);
}
static U counters[5]={};
static int ray(bool back,int mask,const double* a,const double* n,const double* alpha,
             double R,const double* row,double* dst,double* rim){
    // Per ray inputs: [px,py,w,angle (rad),target X,Y,initial launch x,y].
    // Front shooting variables are transverse entrance coordinates. Rear
    // shooting variables are transverse outgoing direction cosines.
    int w=int(row[2]);
    const double px=R*row[0],py=R*row[1],curv=a[5];
    const double r2=px*px+py*py,z2=1.-r2*curv*curv;
    if(!(z2>0.))return 11;
    const double z=curv*r2/(1.+std::sqrt(z2));
    const double sx=curv*px/std::sqrt(z2),sy=curv*py/std::sqrt(z2);
    const double tx=back?row[4]:px,ty=back?row[5]:py;
    double kx=row[6],ky=row[7];
    for(int it=0;it<11;it++){
        ++counters[1];
        V x,u;D dx,dy;
        if(back){
            if(!(kx*kx+ky*ky<.999999))return 12;
            x={px,py,z-a[22]};
            u={kx,ky,std::sqrt(1.-kx*kx-ky*ky)};
            dx={{0.,0.,0.},{1.,0.,-kx/u.z}};
            dy={{0.,0.,0.},{0.,1.,-ky/u.z}};
        }else{
            x={kx,ky,0.};u={0.,std::sin(row[3]),std::cos(row[3])};
            dx={{1.,0.,0.},{0.,0.,0.}};dy={{0.,1.,0.},{0.,0.,0.}};
        }
        const V launch=u;
        double depth=0.,opl=back?0.:u.y*ky;
        double prev=back?n[9+w]:1.,abs=back?alpha[9+w]:0.;
        double minlen=1e20,mincos=1.,hit[16]={};
        for(int i=back?7:0;i<(back?16:6);i++){
            if(i!=5 && (i%2) && (mask&(1<<(i/2))))continue;
            ++counters[2];
            double c=a[i],depth0=x.z-.5*c*x.dot(x),b=u.z-c*x.dot(u);
            double disc=b*b+2.*c*depth0;
            if(!(disc>1e-13))return 21;
            double ca=std::sqrt(disc);
            double L=b>=0.?-2.*depth0/(b+ca):(b-ca)/c;
            if(i)minlen=std::min(minlen,L);
            x=x+u*L;opl+=L*prev;depth+=L*abs;
            V normal=V{0.,0.,1.}-x*c;
            if(!(normal.z>0.))return 22;
            hit[i]=x.x*x.x+x.y*x.y;
            if(i%2==0 && i>0 && (mask&(1<<((i-1)/2))))hit[i-1]=hit[i];
            mincos=std::min(mincos,ca);
            auto hitder=[&](D& d){
                V w=d.x+d.u*L;
                d.x=w-u*(w.dot(normal)/ca);
            };
            hitder(dx);hitder(dy);
            if(i==5){hit[6]=hit[5];break;}
            int id=3*(i/2)+w;
            double next=i%2?1.:n[id],eta=prev/next;
            double s=1.-eta*eta*(1.-disc);
            if(!(s>1.e-13))return 23;
            double cb=std::sqrt(s),kick=cb-eta*ca;
            u=u*eta+normal*kick;
            if(!(u.z>.001))return 24;
            mincos=std::min(mincos,cb);
            auto refract=[&](D& d){
                V du=d.u*eta-d.x*(c*kick);
                d.u=du-normal*(du.dot(u)/cb);
            };
            refract(dx);refract(dy);
            x.z-=a[16+i];prev=next;abs=i%2?0.:alpha[id];
        }
        if(back){
            double L=-x.z/u.z;x=x+u*L;
            minlen=std::min(minlen,L);opl+=L;
            auto sensor=[&](D& d){
                V p=d.x+d.u*L;d.x=p-u*(p.z/u.z);
            };
            sensor(dx);sensor(dy);
        }
        double rx=tx-x.x,ry=ty-x.y;
        if(rx*rx+ry*ry>4.e-24){
            double fx,fy;
            if(!inv(dx.x.x,dy.x.x,dx.x.y,dy.x.y,rx,ry,fx,fy))return 25;
            kx+=fx;ky+=fy;continue;
        }
        if(!(minlen>1.e-10))return 26;
        V at=back?launch:u;
        double nd=back?n[9+w]:n[6+w];
        if(!(at.z-sx*at.x-sy*at.y>0.))return 27;
        dst[0]=nd*(at.x+sx*at.z);dst[1]=nd*(at.y+sy*at.z);
        dst[2]=depth;dst[3]=opl;
        dst[4]=kx;dst[5]=ky;dst[6]=u.x;dst[7]=u.y;
        dst[8]=minlen;dst[9]=mincos;
        // Image-height response to unit tangential momentum at the stop.
        if(back){
            double m00=nd*(1.-sx*kx/at.z),m10=-nd*sy*kx/at.z;
            double m01=-nd*sx*ky/at.z,m11=nd*(1.-sy*ky/at.z);
            for(int k=0;k<2;k++){
                double fx,fy;
                if(!inv(m00,m01,m10,m11,double(k==0),double(k==1),fx,fy))return 28;
                dst[10+k]=dx.x.x*fx+dy.x.x*fy;
                dst[12+k]=dx.x.y*fx+dy.x.y*fy;
            }
        }else{
            dst[10]=dx.x.x;dst[11]=dy.x.x;dst[12]=dx.x.y;dst[13]=dy.x.y;
        }
        dst[14]=std::hypot(rx,ry);
        dst[15]=it+1;
        for(int i=0;i<16;i++)rim[i]=std::max(rim[i],hit[i]);
        ++counters[3];return 0;
    }
    return 29;
}
} // namespace m5

extern "C" int maps(int back,int mask,int count,const double* a,const double* n,const double* alpha,
        double R,const double* rows,double* out,double* rim){
    using namespace m5;
    for(int i=0;i<count;i++){
        ++counters[0];int code=ray(back,mask,a,n,alpha,R,rows+8*i,out+16*i,rim);
        if(code){++counters[4];return code;}
    }
    return 0;
}
extern "C" void counters5(uint64_t* out){
    for(int i=0;i<5;i++){out[i]=m5::counters[i];m5::counters[i]=0;}
}
