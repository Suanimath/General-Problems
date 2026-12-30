// Symmetric divided differences of a fully aimed ray. All states use
// position in the current vertex frame, momentum n * unit direction.
// The columns do not divide by spectral differences. They remain defined
// at equal wavelengths and zero-dispersion catalogue records.
#define XD __device__ __forceinline__
#define XN __device__ __noinline__
struct XVec{
 double x,y,z;
 XD XVec operator+(XVec b)const{return {x+b.x,y+b.y,z+b.z};}
 XD XVec operator-(XVec b)const{return {x-b.x,y-b.y,z-b.z};}
 XD XVec operator*(double a)const{return {x*a,y*a,z*a};}
 XD double dot(XVec b)const{return x*b.x+y*b.y+z*b.z;}
};
struct XState{XVec x,p;};
struct XStep{XVec N,p;double t,b;};
struct XImage{
 double x,y,u,v;
 XD XImage operator+(XImage h)const{return {x+h.x,y+h.y,u+h.u,v+h.v};}
 XD XImage operator*(double a)const{return {x*a,y*a,u*a,v*a};}
 XD double norm()const{return fmax(fmax(fabs(x),fabs(y)),fmax(fabs(u),fabs(v)));}
};
struct XLens{
    double c[16],g[16],n[24],rad,A,B;
    int im[16],count,stop;
    XD double index(int j,int w)const{return im[j]<0?1.:n[3*im[j]+w];}
};
XD XImage xOut(const XState&q){return {q.x.x,q.x.y,q.p.x/q.p.z,q.p.y/q.p.z};}
XD bool xStep(XState&q,double c,double m,double g,XStep&t,bool forward){
    double vv=q.p.dot(q.p),a=q.x.z-.5*c*q.x.dot(q.x),b=q.p.z-c*q.x.dot(q.p);
    double z=b*b+2.*c*vv*a;
    if(!(z>0.))return false;
    t.t=b>0.?-2.*a/(b+sqrt(z)):(b-sqrt(z))/(c*vv);
    if(forward&&t.t<-2.e-9)return false;
    q.x=q.x+q.p*t.t;
    t.N=XVec{0.,0.,1.}-q.x*c;
    double h=t.N.dot(q.p),k=m*m-vv+h*h;
    if(!(t.N.z>0.&&k>0.&&h>0.))return false;
    t.b=(m*m-vv)/(sqrt(k)+h);
    t.p=q.p+t.N*t.b;q.p=t.p;
    q.x.z-=g;
    return q.p.z>0.;
}
struct XSec{
    XVec pm,N,P;
    double t,h,D,K,n;
    XD bool set(XVec in,const XStep&l,const XStep&r,double m){
        t=.5*(l.t+r.t);h=.5*(l.b+r.b);pm=in;
        N=(l.N+r.N)*.5;P=(l.p+r.p)*.5;
        n=m;
        D=N.dot(pm);K=N.dot(P);
        return D>1.e-10&&K>1.e-10;
    }
    XD void step(XState&r,double c,bool material)const{
        XVec x=r.x+r.p*t;
        r.x=x-pm*(N.dot(x)/D);
        XVec p=r.p-r.x*(h*c);
        r.p=p+N*(((material?n:0.)-P.dot(p))/K);
    }
};
XD double xLin(double a,double b,double c,double d,double u,double v){
 return (u*d-b*v)/(a*d-b*c);
}
XN bool xAim(const XLens&s,int w,XVec direction,double u,double v,XState&out,int&reps){
    double x=(u-s.B*direction.x/direction.z)/s.A;
    double y=(v-s.B*direction.y/direction.z)/s.A;
    if(s.stop<0){out=XState{{u,v,0.},direction};return true;}
    for(int l=0;l<14;l++){
        ++reps;
        XState q={{x,y,0.},direction},a={{1.,0.,0.},{}},b={{0.,1.,0.},{}};
        for(int j=0;j<=s.stop;j++){
            XStep t;XSec sec;
            double c=s.c[j],n=s.index(j,w);
            XVec in=q.p;
            if(!xStep(q,c,n,s.g[j],t,false)||!sec.set(in,t,t,n))return false;
            sec.step(a,c,false);sec.step(b,c,false);
        }
        double rx=u-q.x.x,ry=v-q.x.y,D=a.x.x*b.x.y-a.x.y*b.x.x;
        if(!(fabs(D)>1.e-14))return false;
        if(fabs(rx)+fabs(ry)<3.e-13){out=XState{{x,y,0.},direction};return true;}
        x+=(rx*b.x.y-ry*b.x.x)/D;y+=(ry*a.x.x-rx*a.x.y)/D;
    }
    return false;
}
// The first two columns are a basis of unknown entrance offsets. The
// remainder inject one unit of refractive-index change per glass element.
template<int G>
XN bool xDisp(const XLens&s,int w,int v,double t,double u,double z,XImage*out,double*info,int&reps){
    XVec dir={0.,sin(t),cos(t)};
    XState l,r;
    if(!xAim(s,w,dir,s.rad*u,s.rad*z,l,reps)||!xAim(s,v,dir,s.rad*u,s.rad*z,r,reps))return false;
    XVec launch=l.x-r.x;
    XState d[G+2]={};
    d[0].x.x=1.;d[1].x.y=1.;
    XVec start[G]={};
    double D=1.;
    for(int j=0;j<=s.count;j++){
        XStep a,b;
        double c=j<s.count?s.c[j]:0.,g=j<s.count?s.g[j]:0.;
        double m=j<s.count?s.index(j,w):1.,n=j<s.count?s.index(j,v):1.;
        XVec p=(l.p+r.p)*.5;
        if(!xStep(l,c,m,g,a,j>0)||!xStep(r,c,n,g,b,j>0))return false;
        XSec sec;
        if(!sec.set(p,a,b,.5*(m+n)))return false;
        for(int k=0;k<G+2;k++)sec.step(d[k],c,j<s.count&&k>=2&&s.im[j]==k-2);
        if(j==s.stop){
            XVec x=d[0].x,y=d[1].x;
            D=x.x*y.y-y.x*x.y;
            if(!(fabs(D)>1.e-12))return false;
            for(int k=0;k<G;k++){
                XVec q=d[k+2].x;
                start[k]={(y.x*q.y-y.y*q.x)/D,(x.y*q.x-x.x*q.y)/D,0.};
            }
        }
    }
    XImage a=xOut(l),b=xOut(r),avg=(a+b)*.5;
    double h=2./(l.p.z+r.p.z);
    XImage rem=a+b*(-1.);
    out[0]=a;out[1]=b;
    for(int k=0;k<G;k++){
        double x=start[k].x,y=start[k].y;
        XVec q=d[k+2].x+d[0].x*x+d[1].x*y;
        XVec p=d[k+2].p+d[0].p*x+d[1].p*y;
        XImage f={q.x,q.y,(p.x-avg.u*p.z)*h,(p.y-avg.v*p.z)*h};
        out[2+k]=f;
        double dn=s.n[3*k+w]-s.n[3*k+v];
        rem=rem+f*(-dn);
        launch=launch-start[k]*dn;
    }
    info[0]=rem.norm();info[1]=fmax(fabs(launch.x),fabs(launch.y));info[2]=D;
    return isfinite(info[0]+info[1]+D);
}
#undef XD
#undef XN
