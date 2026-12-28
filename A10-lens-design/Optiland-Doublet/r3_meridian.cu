// Global contraction from a common detector. Each observation is
// Z_i=I_i/P'_i and the scaled error is P'_i (D-Z_i)/W'_i.
// Use a univariate Taylor enclosure in I_i, then a 2D ellipsoid.
DX double upmag(I a){return fmax(fabs(a.a),fabs(a.b));}
DX double pin(double a,I x){return fmax(x.a,fmin(x.b,a));}
struct Merit2 {
    I m[6],s[3],weight;
    double err;
    __device__ Merit2():err(0.){}
    DX void observe(I a,I b,I c,I w,double e){
        m[0]=m[0]+w*sq(a);m[1]=m[1]+w*a*b;m[2]=m[2]+w*a*c;
        m[3]=m[3]+w*sq(b);m[4]=m[4]+w*b*c;m[5]=m[5]+w*sq(c);
        s[0]=s[0]+w*a;s[1]=s[1]+w*b;s[2]=s[2]+w*c;weight=weight+w;
        err=__dadd_ru(err,__dmul_ru(w.b,__dmul_ru(e,e)));
    }
    DX bool center(){
        if(!(weight.a>0.&&weight.valid()))return false;
        m[0]=m[0]-sq(s[0])/weight;m[1]=m[1]-s[0]*s[1]/weight;
        m[2]=m[2]-s[0]*s[2]/weight;m[3]=m[3]-sq(s[1])/weight;
        m[4]=m[4]-s[1]*s[2]/weight;m[5]=m[5]-sq(s[2])/weight;
        return true;
    }
    DX void accumulate(const Merit2& z){
        for(int j=0;j<6;j++)m[j]=m[j]+z.m[j];
        err=__dadd_ru(err,z.err);
    }
    __device__ bool reduce(I& t,I& u,I budget,I&lower){
        for(int j=0;j<6;j++)if(!m[j].valid())return true;
        if(!isfinite(err)||!budget.valid())return true;
        // Pick a dual test point using ordinary doubles. Validity of
        // the interval certificate does not depend on this choice.
        double a=midx(m[1]),b=midx(m[2]),A=midx(m[3]),B=midx(m[4]),C=midx(m[5]);
        double det=A*C-B*B,T=0.,U=0.,best=INFINITY;
        for(int k=0;k<5;k++){
            double x,y;
            if(k==0){
                x=det>0.?(B*b-a*C)/det:0.;y=det>0.?(a*B-b*A)/det:0.;
                x=pin(x,t);y=pin(y,u);
            }else if(k<3){
                x=k==1?t.a:t.b;y=C>0.?pin(-(b+x*B)/C,u):0.;
            }else{
                y=k==3?u.a:u.b;x=A>0.?pin(-(a+y*B)/A,t):0.;
            }
            double q=x*(2.*a+A*x+B*y)+y*(2.*b+B*x+C*y);
            if(q<best){best=q;T=x;U=y;}
        }
        I j(T),k(U),jf=m[3]*j+m[4]*k,ky=m[4]*j+m[5]*k;
        I base=m[0]-jf*j-ky*k;
        I f=I(2.)*(m[1]+jf),g=I(2.)*(m[2]+ky);
        I target=sq(root(budget)+root(I(err)));
        I L=base+f*t+g*u;
        lower=L;
        if(!(L.valid()&&target.valid()))return true;
        if(L.a>target.b)return false;
        I room=target-L;
        I r=m[3],h=m[5];
        if(m[5].a>0.){
            I z=r-sq(m[4])/m[5];
            if(z.a>0.){
                I d=room/z;
                t=meet(t,j+hull0(__dsqrt_ru(fmax(0.,d.b))));
            }
        }
        if(m[3].a>0.){
            I z=h-sq(m[4])/m[3];
            if(z.a>0.){
                I d=room/z;
                u=meet(u,k+hull0(__dsqrt_ru(fmax(0.,d.b))));
            }
        }
        // The one-dimensional projection strips remain valid even when
        // the two derivative columns are almost parallel.
        for(int i=0;i<2;i++){
            if(r.a>0.)t=meet(t,(hull0(__dsqrt_ru((r*target).b))-m[1]-m[4]*u)/r);
            if(h.a>0.)u=meet(u,(hull0(__dsqrt_ru((h*target).b))-m[2]-m[4]*t)/h);
            if(empty(t)||empty(u))return false;
        }
        return true;
    }
};
struct ExitAxis {
    I F,y,D,fc,yc,t,u,x,fa,d0,d1;
    Merit2 a;
    DX void init(Exit&ex,I f0,I y0,I D0){
        F=f0;y=y0;D=D0;fc=I(midx(F));yc=I(midx(y));t=F-fc;u=y-yc;
        x=ex.alpha(F)+ex.beta*y;
        fa=ex.alpha(fc);
        // Center the scaled focal coefficient near the Gaussian limit.
        d0=I(midx((ex.m+ex.v[1]/fc)/(ex.m-I(1.))));
        d1=I(midx(-ex.v[1]/((ex.m-I(1.))*sq(fc))));
    }
    __device__ int add(Exit&ex,int k,const double*rad){
        I X=loadI(rad),m(ex.L.m[k]),hit;
        Sight r;
        if(!ex.line(k,X,I(0.),I(1.),r,hit))return -11;
        I af=-r.b/ex.den,ay=-r.p-ex.beta*r.b;
        I ac=r.p-fa*r.b+ay*yc;
        I delta=af*t+ay*u;
        I q=ac+delta;
        if(loabs(q)>1.)return 12;
        Bend z,z0;
        if(!z.last(r,m,q)||!z0.last(r,m,ac))return 0;
        if(z.W.b<=0.)return 13;
        if(!(z.P.nz()&&z0.P.nz()))return 0;
        I dp=z.derivative(m,q);
        I h=I(1.)-sq(q),g=sq(m)-sq(q);
        I e=inverse(root(h)),b=inverse(root(g));
        I ddp=z.W*q*(e/h-b/g)-z.P*sq(e-b);
        I grad=(z0.P-ac*z0.derivative(m,ac))/sq(z0.P);
        I half=-(q*ddp*I(.5)+(z.P-q*dp)*dp/z.P)/sq(z.P);
        I R=half*sq(delta);
        double w=(I(rad[2])*sq(z.P)/I(z.W.maxsq())).a;
        if(w>0.&&R.valid()&&grad.valid()&&isfinite(w)){
            a.observe(ac/z0.P-d0,grad*af-d1,grad*ay,I(w),upmag(R));
        }
        return 0;
    }
    DX int result(I&bottom){
        if(!a.center())return 0;
        I budget=I(x.maxsq())*I(.004300650000000001)*I(9.)/I(2500.);
        if(!a.reduce(t,u,budget,bottom))return 14;
        F=meet(F,fc+t);y=meet(y,yc+u);
        if(empty(F)||empty(y))return 15;
        I lim=(root(budget)+root(I(a.err)))/root(a.weight);
        I z=d0+d1*t+(a.s[0]+a.s[1]*t+a.s[2]*u)/a.weight;
        if(z.valid()&&lim.valid())D=meet(D,z+hull0(lim.b));
        if(empty(D))return 16;
        return 0;
    }
};
extern "C" __global__ void axismerit(const double*shape,const double*glass,const int*pairs,int N,
        const double*ang,const double*rad,double*box,int*code,int first,int cuts,int level){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N)return;
    Exit ex;
    int e=ex.setup(shape,glass,pairs+2*j);
    double*tab=box+6*j;
    if(e){code[j]=e;return;}
    I F=loadI(tab),y=loadI(tab+2),D=loadI(tab+4);
    for(int r=0;r<cuts;r++){
        ExitAxis a;
        a.init(ex,F,y,D);
        for(int i=0;i<level;i++){
            int h=15-(i*7)%16;
            for(int k=0;k<3;k++){
                e=a.add(ex,k,rad+3*h);
                if(e){code[j]=e;return;}
            }
        }
        I lo;
        e=a.result(lo);
        if(e){code[j]=e;return;}
        F=a.F;y=a.y;D=a.D;
        e=ex.shrink(F,y,2);
        if(e){code[j]=e;return;}
    }
    code[j]=0;
    storeI(tab,F);storeI(tab+2,y);storeI(tab+4,D);
}

