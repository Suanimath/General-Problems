// Fifth-degree rotationally equivariant ray jets.
// p: normalized pupil vector, s: incident transverse optical momentum.
// r=p.p, h=p.s, q=s.s. A vector has the form p*A(r,h,q)+s*B(r,h,q).
// Products of scalar polynomials are in R[r,h,q]/(r,h,q)^3.
#define OJ __device__ __forceinline__
struct O6P {
   double z,r,h,q,rr,rh,rq,hh,hq,qq;
   OJ O6P operator+(const O6P&v)const{
       return {z+v.z,r+v.r,h+v.h,q+v.q,rr+v.rr,rh+v.rh,rq+v.rq,hh+v.hh,hq+v.hq,qq+v.qq};
   }
   OJ O6P operator*(double v)const{
       return {z*v,r*v,h*v,q*v,rr*v,rh*v,rq*v,hh*v,hq*v,qq*v};
   }
   OJ O6P operator-(const O6P&v)const{return *this+v*(-1.);}
   OJ O6P operator*(const O6P&v)const{
       return {z*v.z,z*v.r+r*v.z,z*v.h+h*v.z,z*v.q+q*v.z,
          z*v.rr+rr*v.z+r*v.r, z*v.rh+rh*v.z+r*v.h+h*v.r,
          z*v.rq+rq*v.z+r*v.q, z*v.hh+hh*v.z+h*v.h,
          z*v.hq+hq*v.z+h*v.q+q*v.h,z*v.qq+qq*v.z+q*v.q};
   }
   OJ O6P gradient()const{return {0.,r,h,q};}
   OJ O6P center()const{return {0.,r,h,q,rr,rh,rq,hh,hq,qq};}
   OJ double at(double R,double H,double Q)const{
       return z+R*(r+rr*R+rh*H+rq*Q)+H*(h+hh*H+hq*Q)+Q*(q+qq*Q);
   }
   // When z=0, expand sqrt(n^2+w) or its reciprocal through w^2.
   OJ O6P axial(double n)const{
       O6P v=*this*(1./(n*n));
       return (O6P{1.}+v*.5-v*v*.125)*n;
   }
   OJ O6P raxial(double n)const{
       O6P v=*this*(1./(n*n));
       return (O6P{1.}-v*.5+v*v*.375)*(1./n);
   }
};
struct O6V {
   O6P p,s;
   OJ O6V operator+(const O6V&b)const{return {p+b.p,s+b.s};}
   OJ O6V operator-(const O6V&b)const{return {p-b.p,s-b.s};}
   OJ O6V operator*(double a)const{return {p*a,s*a};}
   OJ O6V operator*(const O6P&a)const{return {p*a,s*a};}
   OJ O6P dot(const O6V&v)const{
       O6P x=p*v.p,y=p*v.s+s*v.p,z=s*v.s;
       return {0.,x.z,y.z,z.z,x.r,x.h+y.r,x.q+z.r,y.h,y.q+z.h,z.q};
   }
   OJ void at(double x,double y,double a,double&u,double&v)const{
       double r=x*x+y*y,h=y*a,q=a*a;
       double k=p.at(r,h,q);
       u=x*k;v=y*k+a*s.at(r,h,q);
   }
   OJ O6V third()const{
       return {{p.z,p.r,p.h,p.q},{s.z,s.r,s.h,s.q}};
   }
   // Aiming is implicit. The first order stop image is R p, hence the
   // transverse inverse series requires only one cubic substitution.
   OJ O6V repair(const O6V&aim,double radius)const{
       O6V lead={p-aim.p.center()*(p.z/radius),s-aim.s.center()*(p.z/radius)};
       O6V dv={aim.p.gradient()*(-1./radius),aim.s.gradient()*(-1./radius)};
       O6V unit={{1.},{}},dir={{},{1.}};
       O6P dr=dv.dot(unit)*2.,dh=dv.dot(dir);
       return lead+dv*lead.p.gradient()+O6V{dr*lead.p.r+dh*lead.p.h,dr*lead.s.r+dh*lead.s.h};
   }
   OJ static void disk(int m,double a,double b,double c,double*out,int n){
       double y=double(m);
       out[0]=sqrt(y+1.)*(a/(y+1.)+b/(y+2.)+c/(y+3.));
       if(n>=2)out[1]=sqrt(y+3.)*(b/((y+2.)*(y+3.))+2.*c/((y+3.)*(y+4.)));
       if(n>=3)out[2]=sqrt(y+5.)*2.*c/((y+3.)*(y+4.)*(y+5.));
   }
   // Use complex Y+iX and a polar angle measured from the field axis.
   // Fourier m=0,1,-1,2,-2,3. Coefficient 0 is the y centroid.
   OJ void modes(double a,double*w)const{
       double q=a*a;
       double p0=p.z+q*(p.q+q*p.qq),p1=p.r+q*p.rq,p2=p.rr;
       double u=a*(p.h+q*p.hq),v=a*p.rh,z=q*p.hh;
       double s0=a*(s.z+q*(s.q+q*s.qq)),s1=a*(s.r+q*s.rq),s2=a*s.rr;
       double i=q*(s.h+q*s.hq),j=q*s.rh,k=q*a*s.hh;
       disk(0,s0,s1+.5*(k+u),s2+.5*v,w,3);
       disk(1,p0+.5*i,p1+.5*(z+j),p2,w+3,3);
       disk(1,.5*i,.25*z+.5*j,0.,w+6,2);
       disk(2,.5*u+.25*k,.5*v,0.,w+8,2);
       disk(2,.25*k,0.,0.,w+10,1);
       disk(3,.25*z,0.,0.,w+11,1);
   }
};
struct O6Jet {
    O6V y,p;
    OJ void start(double stop,double A,double B){
        y={{stop/A},{-B/A}};p={{},{1.}};
    }
    // At entry y is a vertex-plane intersection and p the transverse
    // optical momentum. Propagation to the incident cap is signed.
    // The returned y and p are defined on the same plane after refraction.
    __device__ __noinline__ O6V refract(double c,double n,double m,O6V&U){
        O6P nperp=p.dot(p),yp=y.dot(p),Pz=(nperp*(-1.)).axial(n);
        O6P t0=y.dot(y)*(.5*c/n);
        O6P t=t0+t0*(yp*(c/n)+nperp*(.5/(n*n)))+t0*t0*(.5*c*n);
        O6V X=y+p*t;
        O6P z=Pz*t,w=Pz-yp*c-t*(c*n*n);
        O6P arg=(w*w).center();
        O6P gain=arg.axial(m)-w;
        p=p-X*(gain*c);
        U=p*(p.dot(p)*(-1.)).raxial(m);
        y=X-U*z;
        return X;
    }
};
#undef OJ
