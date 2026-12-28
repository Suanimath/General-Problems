// A first-order Taylor model on [-1,1]^3 (entrance curvature, power,
// thickness times exit curvature). All five elements are intervals.
DX I magbox(double m){return I(-m,m);}
DX I minusone(){return I(-1.,1.);}
struct AxisBox {
    I mid[5],half[5],zone[5];
    DX void init(Rear& r){
        I L[5]={r.c,r.F,r.y,r.h,r.z};
        for(int j=0;j<5;j++){
            if(!L[j].valid())L[j]=I(0.);
            mid[j]=I(midx(L[j]));half[j]=I(hiabs(L[j]-mid[j]));
            zone[j]=minusone();
        }
    }
    DX bool exportTo(Rear& r){
        I t[5]={r.c,r.F,r.y,r.h,r.z};
        // z is projected out as an absolute coordinate. Its input may
        // have been unbounded, so never intersect its physical interval
        // with the placeholder used to initialise a local Taylor model.
        for(int j=0;j<4;j++){
            if(!t[j].valid())continue;
            if(!narrow(t[j],mid[j]+half[j]*zone[j]))return false;
        }
        r.c=t[0];r.F=t[1];r.y=t[2];r.h=t[3];r.z=t[4];
        return true;
    }
};
struct Form {
    I a,b,c,d,e;
    __device__ Form(){}
    __device__ Form(I center):a(center){}
    __device__ Form(I A,I B,I C,I D,I E):a(A),b(B),c(C),d(D),e(E){}
    DX I linear(){return magbox(__dadd_ru(__dadd_ru(hiabs(b),hiabs(c)),hiabs(d)));}
    DX I delta(){return linear()+e;}
    DX I range(){return a+delta();}
    DX bool ok(){return a.valid()&&b.valid()&&c.valid()&&d.valid()&&e.valid();}
};
DX Form operator-(Form x){return Form(-x.a,-x.b,-x.c,-x.d,-x.e);}
DX Form operator+(Form x,Form y){return Form(x.a+y.a,x.b+y.b,x.c+y.c,x.d+y.d,x.e+y.e);}
DX Form operator+(I x,Form y){y.a=x+y.a;return y;}
DX Form operator+(Form y,I x){return x+y;}
DX Form operator-(Form x,Form y){return x+(-y);}
DX Form operator-(I x,Form y){return x+(-y);}
DX Form operator-(Form y,I x){return (-x)+y;}
DX Form operator*(I x,Form y){return Form(x*y.a,x*y.b,x*y.c,x*y.d,x*y.e);}
DX Form operator*(Form x,I y){return y*x;}
DX Form operator*(Form x,Form y){
    I rem=x.a*y.e+x.e*y.a+x.delta()*y.delta();
    return Form(x.a*y.a,x.a*y.b+x.b*y.a,x.a*y.c+x.c*y.a,x.a*y.d+x.d*y.a,rem);
}
DX Form squareF(Form x){
    I a=I(2.)*x.a;
    return Form(sq(x.a),a*x.b,a*x.c,a*x.d,a*x.e+sq(x.delta()));
}
DX Form divideF(Form x,Form y,I domain){
    I r=inverse(y.a);
    I a=x.a*r;
    Form z(a,(x.b-y.b*a)*r,(x.c-y.c*a)*r,(x.d-y.d*a)*r,I(0.));
    z.e=(x.e-a*y.e-z.linear()*y.delta())/domain;
    return z;
}
DX Form operator/(Form x,Form y){
    return divideF(x,y,y.range());
}
DX Form rootF(Form x){
    I a=root(x.a),b=root(x.range()),s=inverse(I(2.)*a);
    return Form(a,x.b*s,x.c*s,x.d*s,(x.e-sq(x.delta()/(a+b)))*s);
}
struct Row {
    I col[6],err;
    DX void assemble(AxisBox&f,Form a,Form b,I v){
        // z=v^-1 * ... ; the coefficient of z is v or zero.
        Form c=f.mid[3]*a+b;
        col[0]=c.a+v*f.mid[4];col[1]=c.b;col[2]=c.c;col[3]=c.d;
        col[4]=a.a*f.half[3];col[5]=v*f.half[4];
        err=c.e+magbox(f.half[3].b)*a.delta();
    }
    DX bool ok(){
        if(!err.valid())return false;
        for(int j=0;j<6;j++)if(!col[j].valid())return false;
        return true;
    }
};
DX Form in1(AxisBox&f){return Form(f.mid[0],f.half[0],I(0.),I(0.),I(0.));}
DX Form in2(AxisBox&f){return Form(f.mid[1],I(0.),f.half[1],I(0.),I(0.));}
DX Form in3(AxisBox&f){return Form(f.mid[2],I(0.),I(0.),f.half[2],I(0.));}

// Normalized meridional aperture p, A. Terms that vanish at r=0 are
// calculated by rationalized differences. r is the squared input radius.
struct AxisRay {
    Form offset,drift,outgoing;
    I weight;
    __device__ int compute(Rear&r,AxisBox&f,int k,int ring,const double*rad){
        I m=r.l.m[k],q=r.l.q[k],R=r.l.R[k],b=r.l.b[k];
        I p=r.l.col(13+16*k+ring),A=r.l.col(61+16*k+ring);
        I rho=sq(loadI(rad+3*ring)),w=root(I(1.)-rho*sq(p));
        Form c=in1(f),F=in2(f),y=in3(f),t=p+A*c;
        Form L=rho*squareF(t);
        if(L.range().b>=1.)return 0;
        Form j=rootF(I(1.)-L),g=rootF(sq(m)-L);
        Form K=g-j;
        Form den=I(1.)-rho*p*t+w*j;
        if(den.range().a<=0.)return 0;
        // Nonparaxial part of the entrance vertex-intercept increment.
        Form e=A*((K-q)+K*(rho*p*t-(I(1.)-w)*(I(1.)-j))/den);
        Form P=p-c*(q*A+e),B=m*A+e;
        Form hc=in1(f);
        Form sd=inverse(r.l.mD)*(r.l.rD+hc);
        Form alpha=inverse(r.l.qD)*(r.l.rD+r.l.invb*F);
        Form E0=r.l.invb*F;
        Form gk=inverse(m)*(R+c);
        Form R0=(p-R*A)-gk*e;
        I dm=m-r.l.mD,dr=R-r.l.rD;
        Form dev=k==1?Form(I(0.)):inverse(m)*(dr-dm*sd);
        Form E=k==1?E0:E0+dm*alpha-dr+q*dev*y;
        if(E.range().a<=0.)return 0;
        // p3 - d A3 = R0 + dev B.  This is the small coefficient of y.
        Form U=P-(alpha-c)*B-y*(R0+dev*B);
        Form H=rho*squareF(U),wp=sq(m)-rho*squareF(P);
        if(H.range().b>=1.||wp.range().a<=0.)return 0;
        Form w3=rootF(wp),gamma=rootF(sq(m)-H),delta=rootF(I(1.)-H);
        Form den4=sq(m)-rho*P*U+w3*gamma;
        if(den4.range().a<=0.)return 0;
        Form D=gamma-delta;
        Form T=-inverse(m)*((D-q)+D*(rho*P*U-(m-w3)*(m-gamma))/den4);
        // A4' + B_gauss Pi = R0/E + (1+x B_gauss) T (B+uP).
        Form coeff=I(1.)+(alpha-c+dev*y)/E;
        Form pi=U+(inverse(m)+T)*(P-U);
        I lim=pi.range();
        if(!lim.nz())return 0;
        Form a=-(R0/E+coeff*T*B)/pi;
        Form b0=-(coeff*T*P)/pi;
        if(k!=1){
            Form base=E*E0;
            if(base.range().a<=0.)return 0;
            a=a+(dr-dm*alpha)/base;
            b0=b0-dm*inverse(m)*(R-q*c)*(alpha-sd)/base;
        }
        if(!(a.ok()&&b0.ok()))return -1;
        offset=a;drift=b0;outgoing=pi;
        weight=I((I(rad[3*ring+2])*rho*sq(lim)).a);
        return 1;
    }
};

