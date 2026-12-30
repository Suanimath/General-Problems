// Centered spheres in local vertex coordinates. All ray quantities are doubles.
// There is no optional clipping of failed rays or interpolation of misses.
struct Vec {
    double x,y,z;
    __device__ Vec operator+(Vec v) const {return {x+v.x,y+v.y,z+v.z};}
    __device__ Vec operator*(double k) const {return {x*k,y*k,z*k};}
    __device__ double dot(Vec v) const {return x*v.x+y*v.y+z*v.z;}
    __device__ Vec cross(Vec v) const {return {y*v.z-z*v.y,z*v.x-x*v.z,x*v.y-y*v.x};}
    __device__ bool finite() const {return isfinite(x)&&isfinite(y)&&isfinite(z);}
};
struct Observation {
    double status,surface,x,y,sx,sy,X,Y,steps,error,path,margin,limiting,op,tau;
    double sag_error,norm_error,snell_error,ci,ct,dz,stop_margin,det,sigma,replayed;
};
static_assert(sizeof(Observation)==25*sizeof(double),"observation layout");
struct Face {Vec p,n; double t,ci;};
struct Bend {Vec d; double eta,ct,k;};
struct Target {double x,y,u,v;};
constexpr double RAD=0.01745329251994329576923690768489;
constexpr double AIM=5.e-13;

__device__ inline int intersect(Vec pos,Vec dir,double c,Face& h) {
    double a=dir.z-c*dir.dot(pos);
    double b=c*pos.dot(pos)-2.*pos.z;
    double disc=a*a-c*b*dir.dot(dir);
    if(!isfinite(disc))return -11;
    if(!(disc>0.))return -1;
    double root=sqrt(disc);
    h.t=a>0.?b/(a+root):(a-root)/(c*dir.dot(dir));
    h.p=pos+dir*h.t;
    h.n={-c*h.p.x,-c*h.p.y,1.-c*h.p.z};
    h.ci=h.n.dot(dir);
    if(!h.p.finite()||!isfinite(h.ci))return -11;
    if(!(h.n.z>0.)||!(h.ci>0.))return -3;
    return 1;
}
__device__ inline int refract(Vec dir,const Face& h,double eta,Bend& r) {
    double q=1.-eta*eta*(1.-h.ci*h.ci);
    if(!(q>0.))return -5;
    r.eta=eta;
    r.ct=sqrt(q);
    r.k=r.ct-eta*h.ci;
    r.d=dir*eta+h.n*r.k;
    if(!r.d.finite())return -11;
    return r.d.z>0.?1:-6;
}

// Differentiate F(p+t d)=0, then |d_out|^2=1. No finite differences.
__device__ inline Vec move_tangent(Vec dp,Vec dd,Vec d,const Face& h) {
    Vec z=dp+dd*h.t;
    return z+d*(-z.dot(h.n)/h.ci);
}
__device__ inline Vec bend_tangent(Vec dp,Vec dd,double c,const Face& h,const Bend& r) {
    Vec z=dd*r.eta+dp*(-r.k*c);
    return z+h.n*(-r.d.dot(z)/r.ct);
}
__device__ inline int prefix(const double* s,int stop,int w,Vec d,double x,double y,
                              Target& hit,Target& jac,int& face) {
    Vec p={x,y,0.},px={1.,0.,0.},py={0.,1.,0.},dx={},dy={};
    double n=1.;
    for(int j=0;j<=stop;j++){
        face=j;
        const double* row=s+6*j;
        Face h;
        int ok=intersect(p,d,row[0],h);
        if(ok<0)return ok;
        px=move_tangent(px,dx,d,h);
        py=move_tangent(py,dy,d,h);
        if(j==stop){
            hit={h.p.x,h.p.y,0.,0.};
            jac={px.x,py.x,px.y,py.y};
            return px.finite()&&py.finite()?1:-11;
        }
        Bend r;
        ok=refract(d,h,n/row[3+w],r);
        if(ok<0)return ok;
        dx=bend_tangent(px,dx,row[0],h,r);
        dy=bend_tangent(py,dy,row[0],h,r);
        d=r.d;p=h.p;p.z-=row[1];n=row[3+w];
    }
    return -11;
}

// Solve for the entrance line. The temporary iterates do not certify physical
// propagation. Replay subsequently enforces all apertures and signed distances.
__device__ inline int solve_stop(const double* s,int stop,int w,const double* pre,
        Vec d,double tx,double ty,Observation& o) {
    double A=pre[4*w],B=pre[4*w+1];
    o.surface=stop;
    if(!(fabs(A)>1.e-13))return -7;
    double X=tx/A,Y=(ty-B*d.y/d.z)/A;
    if(stop==0){
        double c=s[0],rr=tx*tx+ty*ty,h=1.-c*c*rr;
        if(!(h>0.))return -3;
        Y=ty-d.y/d.z*(c*rr/(1.+sqrt(h)));
    }
    double x0=X,y0=Y,dx=0.,dy=0.,previous=1.e300;
    int halves=0;
    for(int k=1;k<=48;k++){
        Target h={},J={};
        int face=0;
        int ok=prefix(s,stop,w,d,X,Y,h,J,face);
        o.steps=k;o.surface=face;
        double ex=tx-h.x,ey=ty-h.y,r=hypot(ex,ey);
        if(ok<0||!(r<previous)){
            if(k==1||halves>=9)return ok<0?ok:-9;
            dx*=.5;dy*=.5;halves++;
            X=x0+dx;Y=y0+dy;
            continue;
        }
        double det=J.x*J.v-J.y*J.u;
        double sum=J.x*J.x+J.y*J.y+J.u*J.u+J.v*J.v;
        double smax=sqrt(.5*(sum+sqrt(fmax(0.,sum*sum-4.*det*det))));
        o.error=r;o.X=X;o.Y=Y;
        if(!isfinite(det)||!isfinite(smax))return -11;
        o.det=det;
        o.sigma=smax>0.?fabs(det)/smax:0.;
        if(!(o.sigma>1.e-13*fmax(1.,smax)))return -8;
        if(r<=AIM)return 1;
        dx=(ex*J.v-ey*J.y)/det;
        dy=(ey*J.x-ex*J.u)/det;
        previous=r;halves=0;x0=X;y0=Y;
        X=x0+dx;Y=y0+dy;
    }
    return -10;
}

__device__ inline int replay(const double* rows,const double* alpha,int n,int w,int stop,
        Vec d,bool aimed,double tx,double ty,Observation& o,double* log,double* radii) {
    Vec p={o.X,o.Y,0.};
    double vertex=0.,index=1.;
    o.replayed=1.;o.path=1.e300;o.limiting=-1.;o.ci=o.ct=o.dz=1.;
    o.op=aimed?d.y*o.Y:0.;
    for(int j=0;j<=n;j++){
        o.surface=j;
        const double* s=rows+6*j;
        double c=j==n?0.:s[0];
        double* a=log?log+10*j:nullptr;
        Face h;
        int ok=intersect(p,d,c,h);
        if(ok<0)return ok;
        if(a)a[7]=h.t;
        if(j>0){
            o.path=fmin(o.path,h.t);
            if(h.t<0.)return -2;
            o.tau+=alpha[(j-1)*3+w]*h.t;
        }
        p=h.p;
        double r=hypot(p.x,p.y),cap=1.-(c*r)*(c*r);
        if(!(cap>0.))return -3;
        o.op+=index*h.t;
        double residual=fabs(p.z-c*r*r/(1.+sqrt(cap)));
        o.sag_error=fmax(o.sag_error,residual);
        if(!isfinite(o.op)||!isfinite(o.tau)||!isfinite(residual))return -11;
        if(a){a[1]=p.x;a[2]=p.y;a[3]=vertex+p.z;a[9]=o.op;}
        if(j<n&&radii)radii[j]=r;
        if(j<n&&s[2]>=0.){
            double margin=s[2]-r;
            if(a)a[8]=margin;
            if(j==stop){
                o.stop_margin=margin;
                if(aimed) {
                    o.error=hypot(p.x-tx,p.y-ty);
                    if(!(o.error<=2.e-12))return -12;
                }
            } else if(o.limiting<0.||margin<o.margin) {
                o.margin=margin;o.limiting=j;
            }
            // Roundoff at a targeted point on the physical rim is retained
            // in stop_margin. All non-stop apertures are checked strictly.
            if(margin<((aimed&&j==stop)?-2.e-12:0.))return -4;
        }
        Bend out;
        double next=j<n?s[3+w]:1.;
        ok=refract(d,h,index/next,out);
        if(ok<0)return ok;
        Vec snell=h.n.cross(d*index+out.d*(-next));
        o.snell_error=fmax(o.snell_error,sqrt(snell.dot(snell)));
        o.norm_error=fmax(o.norm_error,fabs(out.d.dot(out.d)-1.));
        o.ci=fmin(o.ci,h.ci);o.ct=fmin(o.ct,out.ct);o.dz=fmin(o.dz,out.d.z);
        d=out.d;
        if(a){a[4]=d.x;a[5]=d.y;a[6]=d.z;a[0]=1.;}
        if(j<n){vertex+=s[1];p.z-=s[1];index=next;}
    }
    o.x=p.x;o.y=p.y;o.sx=d.x/d.z;o.sy=d.y/d.z;
    return isfinite(o.sx)&&isfinite(o.sy)?1:-11;
}

__device__ inline void aimed_ray(const double* rows,const double* alpha,int n,
        int stop,const double* pre,int w,double angle,double u,double v,
        Observation& o,double* log,double* radii) {
    const double r=rows[6*stop+2];
    Vec d={0.,sin(RAD*angle),cos(RAD*angle)};
    o.status=solve_stop(rows,stop,w,pre,d,u*r,v*r,o);
    if(o.status>0.)o.status=replay(rows,alpha,n,w,stop,d,true,u*r,v*r,o,log,radii);
    if(log&&o.status<0.)log[10*int(o.surface)]=o.status;
}

extern "C" __global__ void inspect(const double* rows,const double* alpha,int n,
        const double* seeds,int count,int stop,const double* pre,int aim,int detail,
        Observation* summary,double* log){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=3*count)return;
    int w=id%3;
    Observation o={};
    double* track=detail?log+10*id*(n+1):nullptr;
    if(aim){
        const double* a=seeds+3*(id/3);
        aimed_ray(rows,alpha,n,stop,pre,w,a[0],a[1],a[2],o,track,nullptr);
    }else{
        const double* a=seeds+4*(id/3);
        o.X=a[0];o.Y=a[1];
        double norm=hypot(1.,hypot(a[2],a[3]));
        Vec d={a[2]/norm,a[3]/norm,1./norm};
        o.status=replay(rows,alpha,n,w,stop,d,false,0.,0.,o,track,nullptr);
        if(track&&o.status<0.)track[10*int(o.surface)]=o.status;
    }
    summary[id]=o;
}
