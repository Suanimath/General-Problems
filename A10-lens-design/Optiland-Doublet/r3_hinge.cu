// The first two refracting surfaces only are fixed.  Use the positive
// reciprocal thickness h, y=-c4/h and scaled defocus z=h(B-B_gauss).
// No cut on absolute thickness, BFD or the fourth radius is needed.
DX I both(I a,I b){return meet(a,b);}
DX I sym(I a){return hull0(hiabs(a));}
DX bool narrow(I &a,I b){a=meet(a,b);return !empty(a);}
DX bool compatible(I a,I b){return !empty(meet(a,b));}
DX I scalar(double x){return I(x);}
DX bool product(I a,I b,I& h){
    // a*h belongs to b, h nonnegative. Never divide through zero.
    if(a.nz())return narrow(h,b/a);
    if(b.a>0.){
        if(a.b<=0.)return false;
        h.a=fmax(h.a,__ddiv_rd(b.a,a.b));
    }
    if(b.b<0.){
        if(a.a>=0.)return false;
        h.a=fmax(h.a,__ddiv_rd(b.b,a.a));
    }
    return !empty(h);
}
DX bool above(I a,I b,I& h){
    // a*h + b >= 0.
    if(a.b>0.)h.a=fmax(h.a,__ddiv_rd(-b.b,a.b));
    else if(a.b<0.)h.b=fmin(h.b,__ddiv_ru(-b.b,a.b));
    else if(b.b<0.)return false;
    return !empty(h);
}
struct GlassPair {
    I b[3],R[3],m[3],q[3],bD,rD,mD,qD;
    I invb,mc,first,chi;
    const double* in;
    DX I col(int i){return loadI(in+2*i);}
    DX void data(const double*table,const double*glass,const int*pair){
        in=table+218*pair[0];const double* v=glass+3*pair[1];
        #pragma unroll
        for(int k=0;k<3;k++){
            b[k]=col(k);R[k]=col(3+k);m[k]=I(v[k]);q[k]=m[k]-I(1.);
        }
        bD=b[1];rD=R[1];mD=m[1];qD=q[1];
        mc=m[0]-m[2];invb=inverse(bD);
        first=(R[0]-R[2])/mc;
    }
};
struct Rear {
    GlassPair l;
    I c,F,y,h,z;
    I d,g,A,a,x,E[3],dev[3],lam;
    I fc0,coef,T,allowed;
    DX void modes(){
        d=(l.rD-l.qD*c)/l.mD;g=(l.rD+c)/l.mD;
        A=(l.rD+F*l.invb)/l.qD;
        a=A-c;x=a-d*y;lam=A-g;
        #pragma unroll
        for(int k=0;k<3;k++){
            if(k==1){dev[k]=I(0.);E[k]=F*l.invb;continue;}
            I dm=l.m[k]-l.mD,dr=l.R[k]-l.rD;
            dev[k]=(dr-dm*g)/l.m[k];
            E[k]=F*l.invb+dm*A-dr+l.q[k]*dev[k]*y;
        }
        x=meet(x,h*y);
        fc0=l.first-A;
        coef=(dev[0]+dev[2])*lam-dev[0]*dev[2]*(I(1.)-y);
        T=d*lam+coef;
        allowed=fc0+sym(I(.10000000000000002)*E[0]*E[2]/l.mc);
    }
    __device__ int init(const double*table,const double*glass,const int*pair,const double*tab,bool rootbox){
        l.data(table,glass,pair);
        c=l.col(6);F=powrange();h=I(0.,.5);z=I(-INFINITY,INFINITY);
        if(!rootbox){
            c=meet(c,loadI(tab));F=meet(F,loadI(tab+2));
            y=loadI(tab+4);h=meet(h,loadI(tab+6));z=loadI(tab+8);
        }
        I p=l.col(8),r=l.col(11),w=root(I(1.)-sq(p)),t=p+c*r;
        if(!(t.maxsq()<1.))return -1;
        I j=root(I(1.)-sq(t)),k=root(sq(l.mD)-sq(t));
        I K=(k-j),L=I(1.)-p*t+w*j;
        I extra=r*(sq(t)*(inverse(I(1.)+j)-inverse(l.mD+k))
               +K*(p*t-(I(1.)-w)*(I(1.)-j))/L);
        // U=p+c*r - A*(m*r+extra) - y*(p-R*r-g*extra).
        g=(l.rD+c)/l.mD;A=(l.rD+F*l.invb)/l.qD;
        I b=p-l.rD*r-g*extra;
        if(!(b.a>0.))return -2;
        I range=(t-A*(l.mD*r+extra)+I(-1.,1.))/b;
        // Positive isolated power: q(A - R*y/m)>0.
        range.b=fmin(range.b,(A*l.mD/l.rD).b);
        if(rootbox)y=range;
        else y=meet(y,range);
        if(empty(y)||empty(c)||empty(F)||empty(h))return 1;
        return 0;
    }
    __device__ int propagate(int iter){
        for(int pass=0;pass<iter;pass++){
            modes();
            if(empty(x)||!compatible(a,y*(h+d)))return 2;
            if(!product(allowed,T,h))return 3;
            if(!product(y,x,h))return 4;
            // Solve the colour constraint without dividing by x or h.
            I coeff=(l.first-g)*d+coef+(allowed-fc0)*d;
            if(coeff.nz()&&!narrow(y,allowed*a/coeff))return 5;
            I r=h+d;
            if(r.nz()&&!narrow(y,a/r))return 6;
            if(y.nz()&&!narrow(h,a/y-d))return 7;
            if(!narrow(F,((c+r*y)*l.qD-l.rD)*l.bD))return 8;
            I denom=I(1.)-y*l.qD/l.mD;
            if(denom.nz()&&!narrow(c,(A-y*(h+l.rD/l.mD))/denom))return 9;
            // Compress the entrance curvature using the coefficient of
            // thickness in the unscaled F-C constraint.
            if(lam.nz()){
                I dfit=(h*allowed-coef)/lam;
                if(!narrow(c,(l.rD-l.mD*dfit)/l.qD))return 10;
            }
            if(h.a>0.){
                I tst=l.first+sym(I(.10000000000000002)*E[0]*E[2]/l.mc)-T/h;
                if(!narrow(F,(tst*l.qD-l.rD)*l.bD))return 11;
            }
        }
        modes();
        if(empty(x)||h.b<=0.)return 12;
        return 0;
    }
    DX void write(double*out){
        storeI(out,c);storeI(out+2,F);storeI(out+4,y);storeI(out+6,h);storeI(out+8,z);
    }
};

struct Strip {
    I a,b;
    bool valid;
    __device__ Strip():valid(false){}
};
struct Polar {
    Strip ref,prev;
    __device__ int axis(Rear&r,int k,int ring,const double*rad){
        I gi=r.l.m[k],q=r.l.q[k],c=r.c,b=r.l.b[k],R=r.l.R[k];
        I p=r.l.col(13+16*k+ring),A=r.l.col(61+16*k+ring);
        I rho=sq(loadI(rad+3*ring)),v=p+c*A;
        I L=rho*sq(v);
        if(L.a>1.)return 13;
        if(!(L.b<1.))return 0;
        I delta=root(I(1.)-L),gamma=root(sq(gi)-L),w=root(I(1.)-rho*sq(p));
        I run=I(1.)-rho*p*v+w*delta;
        if(!(run.a>0.))return 0;
        // e leaves the paraxial intercept factored out. It is typically
        // much smaller than an interval difference of two intersections.
        I e=A*(L*(inverse(I(1.)+delta)-inverse(gi+gamma))
                 +(gamma-delta)*(rho*p*v-(I(1.)-w)*(I(1.)-delta))/run);
        I de=A-b,dp=p-R*b;
        I ep=dp-c*(q*de+e),ea=gi*de+e;
        I P=p-c*(q*A+e),B=gi*A+e;
        I d=r.d+r.dev[k],D=r.E[k];
        I q0=(I(1.)-r.y)*ep-r.x*ea;
        I U=meet(P-r.y*P-r.x*B,(d-r.a-r.dev[k]*r.y)*gi*b+q0);
        if(!U.valid())return -13;
        I h=rho*sq(U);
        if(h.a>1.)return 14;
        if(!(h.b<1.&&D.nz()))return 0;
        I w2=sq(gi)-rho*sq(P);
        if(w2.a<=0.)return 0;
        I a=root(w2),u=root(sq(gi)-h),t=root(I(1.)-h);
        I den=sq(gi)-rho*P*U+a*u;
        if(!(den.a>0.))return 0;
        I deT=-(h*(inverse(I(1.)+t)-inverse(gi+u)))/gi
              -(u-t)*(rho*P*U-(gi-a)*(gi-u))/(gi*den);
        I depi=(ep+q*q0)/gi+deT*(P-U);
        I out=meet(-b*D+depi,U+(inverse(gi)+deT)*(P-U));
        if(!out.valid())return -14;
        if(!out.nz())return 0;
        I a0=ea/gi+deT*B+depi/D;
        I b0=ep/gi+deT*P+d*depi/D;
        I Z=-a0/out,V=-b0/out;
        if(k!=1){
            I dm=gi-r.l.mD;
            I slope=(r.d+r.dev[k])*r.lam;
            Z=Z+(R-r.l.rD-dm*r.A)/(D*r.E[1]);
            V=V-dm*slope/(D*r.E[1]);
        }
        I tol=root(I(.004300650000000001)*I(9.)/(I(2500.)*I(rad[3*ring+2])*rho*sq(out)));
        Strip s;s.a=Z+sym(tol);s.b=V;s.valid=true;
        if(!s.a.valid()||!s.b.valid())return -15;
        // Single physical sensor, B>=60 and z=h(B-B_gauss).
        if(!above(s.a+inverse(r.E[1])-I(60.),s.b+r.d/r.E[1],r.h))return 15;
        if(ref.valid&&!product(s.a-ref.a,ref.b-s.b,r.h))return 16;
        if(prev.valid&&!product(s.a-prev.a,prev.b-s.b,r.h))return 17;
        if(!ref.valid)ref=s;
        prev=s;
        if(!narrow(r.z,s.a*r.h+s.b))return 18;
        if(!product(s.a,r.z-s.b,r.h))return 19;
        return 0;
    }
};

extern "C" __global__ void projectRear(const double*table,const double*glass,const int*pairs,int N,
        const double*rad,double*box,int*code,int first,int cuts,int level){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N)return;
    Rear r;double*tab=box+10*j;
    int a=r.init(table,glass,pairs+2*j,tab,first);
    if(!a)a=r.propagate(cuts);
    if(a){code[j]=a;return;}
    Polar test;
    for(int i=0;i<level;i++){
        int h=i==0?3:i==1?15:i==2?10:i==3?6:i==4?12:i==5?8:i==6?14:i==7?1:(i<10?2*(i-8):i==10?4:i==11?5:i==12?7:i==13?9:i==14?11:13);
        for(int s=0;s<3;s++){
            int k=s==0?1:s==1?0:2;
            a=test.axis(r,k,h,rad);
            if(a){code[j]=a;return;}
        }
        if(i==0||i==2){
            a=r.propagate(1);
            if(a){code[j]=a;return;}
        }
    }
    if(level){
        a=r.propagate(cuts<2?1:2);
        if(a){code[j]=a;return;}
    }
    r.write(tab);
    code[j]=0;
}

