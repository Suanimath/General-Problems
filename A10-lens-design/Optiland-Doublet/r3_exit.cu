#ifndef INFINITY
#define INFINITY __longlong_as_double(0x7ff0000000000000LL)
#endif
// Prefix through the first three faces. The fourth face, its location,
// the image plane and focal length are all free. Assumes a front tangent stop.
DX double loabs(I a){return a.nz()?fmin(fabs(a.a),fabs(a.b)):0.;}
DX double hiabs(I a){return fmax(fabs(a.a),fabs(a.b));}
DX double midx(I a){return a.a+.5*(a.b-a.a);}
DX I hull0(double z){return I(-z,z);}
DX I meet(I x,I y){return I(fmax(x.a,y.a),fmin(x.b,y.b));}
DX I powrange(){return I(__ddiv_rd(1.,101.),__ddiv_ru(1.,99.));}
DX bool empty(I r){return r.a>r.b;}
DX void storeI(double* ptr,I a){ptr[0]=a.a;ptr[1]=a.b;}
struct Sight {
    I p,w,b; // transverse momentum, axial momentum, w times vertex height
};
struct Exit {
    Camera L;
    I b[3],d[3],v[3],beta,den;
    I m,c2;
    DX int setup(const double *shape,const double *G,const int*pair){
        L.data(shape,G,pair);
        I t,p,A;
        #pragma unroll
        for(int k=0;k<3;k++){
            L.para(k,t,p,b[k],v[k],A);
            d[k]=v[k]/I(L.m[k]);
            if(k==1){
                // The reference prefix forces a diverging first glass.
                if(!(p.b<0.&&b[k].a>0.))return -1;
            }
        }
        m=I(L.m[1]);c2=L.c[2];den=(m-I(1.))*b[1];
        beta=-d[1]/b[1];
        return 0;
    }
    __device__ bool line(int k,I X,I s,I c,Sight&r,I&hit){
        I n=I(L.n[k]),q=I(L.m[k]);
        for(int j=0;j<3;j++){
            I eta=j==0?inverse(n):j==1?n:inverse(q);
            I z=L.c[j],B=c-z*X*s;
            I cos2=sq(B)-sq(z*X);
            if(!(cos2.a>0.&&B.a>0.))return false;
            I inc=root(cos2),e=z*sq(X)/(B+inc);
            I Y=X+e*s,h=c*e;
            I tr=I(1.)-sq(eta)*(I(1.)-cos2);
            if(!(tr.a>0.))return false;
            I K=root(tr)-eta*inc;
            s=eta*s-K*z*Y;c=eta*c+K*(I(1.)-z*h);
            if(!(c.a>0.&&(I(1.)-z*h).a>0.))return false;
            if(j<2)X=Y+(L.t[j]-h)*s/c;
            else{
                r.p=q*s;r.w=q*c;r.b=q*(c*Y-h*s);hit=Y;
            }
        }
        return r.p.valid()&&r.w.valid()&&r.b.valid();
    }
    DX I alpha(I F){return (v[1]+F)/den;}
    DX I slope(int k){return d[k]+b[k]*beta;}
    DX int domain(const double*ang,I F,I&y,Sight &r){
        // Chief at 3 degrees. An exit into air requires |I_out|<=1.
        I X,sa=loadI(ang+8),ca=loadI(ang+10);
        if(!line(1,I(0.),sa,ca,r,X))return -2;
        I B=r.p+beta*r.b;
        if(!B.nz())return -3;
        y=(r.p-r.b*alpha(F)+I(-1.,1.))/B;
        if(!y.valid())return -4;
        return 0;
    }
    __device__ int shrink(I &F,I &y,int repeat){
        I diff=I(L.m[0])-I(L.m[2]);
        I k=v[0]*b[2]-v[2]*b[0];
        I r0=slope(0),r2=slope(2);
        I l=v[0]*r2-v[2]*r0;
        I A=diff*b[0]*b[2],B=diff*(b[0]*r2+b[2]*r0),C=diff*r0*r2;
        for(int it=0;it<repeat;it++){
            I f=alpha(F),x=f+beta*y;
            // y=x*u for some u>=2, for either sign of x.
            if(x.a>0.)y.a=fmax(y.a,2.*x.a);
            if(x.b<0.)y.b=fmin(y.b,2.*x.b);
            if(empty(y))return 1;
            I phi=c2+f+(beta-(m-I(1.))*c2/m)*y;
            if(phi.b<=0.)return 2;
            I TF=b[0]*f+r0*y,TC=b[2]*f+r2*y;
            I ff=(I(L.m[0])-I(1.))*TF-v[0];
            I fc=(I(L.m[2])-I(1.))*TC-v[2];
            double tol=hiabs(I(0.,.10000000000000002)*ff*fc);
            I rhs=hull0(hiabs(I(tol)*x));
            // v_F T_C - v_C T_F - (m_F-m_C) T_F T_C.
            // Center alpha so that close F/C spectra are not subtracted
            // after independently rounding the full focal interval.
            I a0(midx(f));
            I base=(k-A*a0)*a0+(k-A*(f+a0))*(f-a0);
            I c=l-B*f-C*y;
            if(c.nz())y=meet(y,(rhs-base)/c);
            else if(empty(meet(rhs,base+y*c)))return 3;
            if(empty(y))return 3;
            I dg=k-A*(f+a0)-B*y;
            if(dg.nz()){
                I h=a0+(rhs-(k-A*a0)*a0-(l-B*a0-C*y)*y)/dg;
                F=meet(F,h*den-v[1]);
                if(empty(F))return 4;
            }
            f=alpha(F);x=f+beta*y;
            // Unscaled equation, also valid on the planar limit x=y=0.
            I C0=k-A*x-diff*(b[0]*d[2]+b[2]*d[0])*y;
            I L0=diff*d[0]*d[2]*(I(1.)-y);
            if(L0.nz()){
                I u=(hull0(tol)-C0)/L0;
                u.a=fmax(u.a,2.);
                if(empty(u))return 5;
                y=meet(y,x*u);
                if(empty(y))return 5;
            }
        }
        return 0;
    }
};
struct Bend {
    I P,W;
    // I = m sin(incidence) = sin(exit), both signed.
    __device__ bool last(Sight r,I n,I t){
        I a=sq(t),b=sq(n)-a,c=I(1.)-a;
        if(!(b.a>0.&&c.a>0.))return false;
        I u=root(b),v=root(c);
        I C=u*v+a,S=t*(u-v);
        P=(r.p*C+r.w*S)/sq(n);W=(r.w*C-r.p*S)/sq(n);
        return P.valid()&&W.valid();
    }
    DX I derivative(I n,I t){
        return W*(inverse(root(I(1.)-sq(t)))-inverse(root(sq(n)-sq(t))));
    }
};
__device__ int raybox(Exit&ex,Sight r,int k,I F,I y,I &D,I tol,bool chief,const double*ang){
    I n=ex.L.m[k],f=ex.alpha(F),x=f+ex.beta*y;
    I I0=r.p-f*r.b-(r.p+ex.beta*r.b)*y;
    if(loabs(I0)>1.)return 6;
    Bend z;
    if(!z.last(r,n,I0))return 0;
    if(z.W.b<=0.)return 7;
    if(!z.P.nz())return 0;
    I cap;
    if(chief){
        I T=(loadI(ang+8)/loadI(ang+10))/F;
        cap=(I0+x*z.W*T*I(.9949999999999999,1.0050000000000002))/z.P;
    }else{
        I cc=I0/z.P;
        I t(midx(I0));Bend a;
        if(a.last(r,n,t)&&a.P.nz()){
            I grad=(z.P-I0*z.derivative(n,I0))/sq(z.P);
            I b=meet(cc,t/a.P+grad*(I0-t));
            if(!empty(b)&&b.valid())cc=b;
        }
        cap=cc+hull0(hiabs(tol*x*z.W/z.P));
    }
    if(!cap.valid())return 0;
    D=meet(D,cap);
    return empty(D)?(chief?8:9):0;
}
extern "C" __global__ void cover(const double*shape,const double*glass,const int*pairs,int N,
        const double*ang,const double*rad,double*box,int*code,int first,int cuts,int level){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N)return;
    Exit ex;
    int a=ex.setup(shape,glass,pairs+2*j);
    double*tab=box+6*j;
    if(a){code[j]=a;return;}
    I F=powrange(),y,D;Sight chief;
    a=ex.domain(ang,F,y,chief);
    if(a){code[j]=a;return;}
    if(!first){
        F=meet(F,loadI(tab));y=meet(y,loadI(tab+2));
        if(empty(F)||empty(y)){code[j]=10;return;}
    }
    a=ex.shrink(F,y,cuts);
    if(a){code[j]=a;return;}
    I f=ex.alpha(F),x=f+ex.beta*y;
    // D=1+x B. Infinite initial intervals are intersected, never multiplied.
    D=I(-INFINITY,INFINITY);
    if(x.a>=0.)D.a=(I(1.)+I(60.)*x).a;
    if(x.b<=0.)D.b=(I(1.)+I(60.)*x).b;
    if(!first)D=meet(D,loadI(tab+4));
    if(empty(D)){code[j]=11;return;}
    a=raybox(ex,chief,1,F,y,D,I(0.),true,ang);
    if(a){code[j]=a;return;}
    int ring[6]={15,11,6,14,9,3};
    for(int i=0;i<level;i++){
        int k=i%3,h=ring[i/3];
        I X=loadI(rad+3*h),hit;
        Sight r;
        if(!ex.line(k,X,I(0.),I(1.),r,hit)){code[j]=-5;return;}
        I tol=root(I(.004300650000000001)*I(9.)/(I(2500.)*I(rad[3*h+2])));
        a=raybox(ex,r,k,F,y,D,tol,false,ang);
        if(a){code[j]=a;return;}
    }
    code[j]=0;
    storeI(tab,F);storeI(tab+2,y);storeI(tab+4,D);
}

