// Chief and marginal optical invariants with the pupil origin at the
// physical stop. Source convention: d line, y and n*theta, signed curvature.
// The geometric third-order term includes transfer to the Gaussian plane;
// the zeroth-order defocus and distortion are eliminated in the lens score.
#define OMDEV __device__ __forceinline__
struct OMMoments{
    double S,C,D,E,uf,uc,vf,vc,P;
    OMDEV void translate(double z){
        // Change the pupil reference q -> q+z*s
        double d=z*(2.*C+z*S);
        D+=d;E+=2.*d;C+=z*S;
        vf+=z*uf;vc+=z*uc;
    }
    OMDEV void features(double f,double rho,double m2,double m4,double*x)const{
        const double k=-500.*f, u=1000.*f*rho*sqrt(.5),v=1000.*f*sqrt(m2);
        x[0]=k*rho*rho*rho*S/6.;
        x[1]=k*rho*rho*C*sqrt((2./3.)*m2);
        x[2]=k*rho*(D+.5*E)*sqrt(.5*fmax(0.,m4-m2*m2));
        x[3]=k*rho*E*sqrt(.125*m4);
        x[4]=u*(uf-uc)/sqrt(6.);x[5]=u*(uf+uc)/sqrt(18.);
        x[6]=v*(vf-vc)/sqrt(6.);x[7]=v*(vf+vc)/sqrt(18.);
    }
};
struct OMPencil {
    double h,y,p,v; // two columns before refraction
    double n,dF,dC; // current medium
    OMMoments m;
    OMDEV void refract(double c,double index,double f_d,double c_d){
        double power=c*(index-n),q=power/(n*index),t=n*index*c*c;
        double k=p+n*c*h,l=v+n*c*y;
        m.S+=q*h*h*(2.*k*k-t*h*h);
        m.C+=q*h*(k*k*y+k*h*l-t*h*h*y);
        m.D+=q*(h*h*l*l+k*k*y*y-t*h*h*y*y);
        m.E+=q*2.*h*y*(2.*k*l-t*h*y);
        m.P+=q;
        double u=-(f_d-dF)*c*h,a=-(c_d-dC)*c*h;
        m.uf+=u*h;m.vf+=u*y;m.uc+=a*h;m.vc+=a*y;
        p-=power*h;v-=power*y;
        n=index;dF=f_d;dC=c_d;
    }
    OMDEV void advance(double b){ // b = physical distance / n
        double q=b*p*p/(n*n);
        m.S+=q*p*p;m.C+=q*p*v;m.D+=q*v*v;m.E+=2.*q*v*v;
        double t=b*p/n;
        m.uf+=t*p*dF;m.vf+=t*v*dF;
        m.uc+=t*p*dC;m.vc+=t*v*dC;
        h+=b*p;y+=b*v;
    }
    OMDEV double determinant()const{return h*v-y*p;}
    // Gauge-invariant recentering of the current beam at a typical stop.
    OMDEV void centre(){
        double z=-y/h;
        y=0.;v+=p*z;m.translate(z);
    }
};
#undef OMDEV
