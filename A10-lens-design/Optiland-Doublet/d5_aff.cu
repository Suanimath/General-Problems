// Four independent centered affine variables. Last coordinate (defocus)
// has a separate linear term which is eliminated only after the full field sum.
DX I unit5(){return I(-1.,1.);}
struct J4 {
    I a,b[4],e;
    __device__ J4(){}
    __device__ J4(I v):a(v){}
    DX I lin()const{return sym(b[0])+sym(b[1])+sym(b[2])+sym(b[3]);}
    DX I delta()const{return lin()+e;}
    DX I range()const{return a+delta();}
};
DX J4 operator+(J4 u,J4 v){
    J4 x(u.a+v.a);for(int j=0;j<4;j++)x.b[j]=u.b[j]+v.b[j];
    x.e=u.e+v.e;return x;
}
DX J4 operator-(J4 u){
    J4 x(-u.a);for(int j=0;j<4;j++)x.b[j]=-u.b[j];x.e=-u.e;return x;
}
DX J4 operator-(J4 u,J4 v){return u+(-v);}
DX J4 operator*(I v,J4 x){
    J4 y(v*x.a);for(int j=0;j<4;j++)y.b[j]=v*x.b[j];
    y.e=v*x.e;return y;
}
DX J4 operator*(J4 x,I v){return v*x;}
DX J4 operator*(J4 u,J4 v){
    J4 x(u.a*v.a);for(int j=0;j<4;j++)x.b[j]=u.b[j]*v.a+u.a*v.b[j];
    x.e=u.e*v.a+u.a*v.e+u.delta()*v.delta();return x;
}
DX J4 sq4(J4 u){
    J4 x(sq(u.a));for(int j=0;j<4;j++)x.b[j]=I(2.)*u.a*u.b[j];
    x.e=I(2.)*u.a*u.e+sq(u.delta());return x;
}
DX J4 root4(J4 u){
    I a=root(u.a),b=root(u.range()),t=inverse(I(2.)*a);
    J4 x(a);for(int j=0;j<4;j++)x.b[j]=u.b[j]*t;
    x.e=(u.e-sq(u.delta()/(a+b)))*t;return x;
}
DX J4 operator/(J4 u,J4 v){
    I t=inverse(v.a);J4 x(u.a*t);
    for(int j=0;j<4;j++)x.b[j]=(u.b[j]-v.b[j]*x.a)*t;
    x.e=(u.e-x.a*v.e-x.lin()*v.delta())/v.range();return x;
}
struct AxisBox {
    I mid[4],half[4],zone[4];
    DX void init(Gap&r){
        I L[4]={r.r,r.c,r.F,r.v};
        for(int i=0;i<4;i++){mid[i]=I(midx(L[i]));half[i]=I(hiabs(L[i]-mid[i]));zone[i]=unit5();}
    }
    DX J4 variable(int i){
        J4 v(mid[i]);v.b[i]=half[i];return v;
    }
    DX bool save(Gap&r){
        I W[4];
        for(int i=0;i<4;i++)W[i]=mid[i]+half[i]*zone[i];
        return narrow(r.r,W[0])&&narrow(r.c,W[1])&&narrow(r.F,W[2])&&narrow(r.v,W[3]);
    }
};
struct Row {
    I col[6],err;
    DX bool set(J4 A,J4 B,I ds){
        I s(midx(ds));
        J4 v=A+s*B;
        col[0]=v.a;
        for(int j=0;j<4;j++)col[j+1]=v.b[j];
        col[5]=B.a;
        err=v.e+(ds-s)*B.delta();
        for(int j=0;j<6;j++)if(!col[j].valid())return false;
        return err.valid();
    }
};
struct GField {
    J4 c,t,H[2],E[2],P[2],U[2],V[2],NN[2];
    I p[2],H2[2],w,s,L,m,dm;
    J4 A,g,F,v,x,rate;
    Row row[2];
    __device__ __noinline__ int through3(Gap&r,AxisBox&f,const double*ray,int k){
        p[0]=loadI(ray);p[1]=loadI(ray+2);w=loadI(ray+4);
        H2[0]=loadI(ray+6);H2[1]=loadI(ray+8);
        L=loadI(ray+10);s=loadI(ray+12);
        m=r.at(9+k);dm=m-r.m;
        J4 gap=f.variable(0);c=f.variable(1);F=f.variable(2);v=f.variable(3);
        t=inverse(r.H)*gap;
        A=inverse(r.q)*(r.u+F);g=inverse(r.m)*(r.u+c);
        x=A-c-(g-c)*v;
        rate=x*t;
        for(int j=0;j<2;j++)H[j]=p[j]/r.u+t*(H2[j]-r.H*p[j]/r.u);
        J4 K0=p[0]+c*H[0],K1=p[1]+c*H[1];
        J4 kk=sq4(K0)+sq4(K1)+sq(L)*sq4(t*c);
        if(kk.range().a>1.)return 2;
        if(kk.range().b>=1.)return 0;
        J4 aa=root4(one()-kk),bb=root4(sq(m)-kk);
        J4 den=one()-p[0]*K0-p[1]*K1+w*aa;
        if(den.range().a<=0.)return 0;
        J4 sag=c*(sq4(H[0])+sq4(H[1]))/den;
        J4 boost=kk*(J4(one())/(one()+aa)-J4(one())/(m+bb));
        J4 kc=inverse(w)*(boost+(one()-w)*(m-one()));
        J4 kk3=inverse(w)*(bb-aa);
        for(int j=0;j<2;j++){
            E[j]=kc*H[j]+p[j]*kk3*sag;
            J4 B=m*H[j]+E[j];
            NN[j]=t*(r.H*p[j]-r.u*H2[j])-g*(dm*H[j]+E[j]);
            P[j]=p[j]-c*((m-one())*H[j]+E[j]);
            V[j]=(A-c)*B+v*NN[j];  // V = x*B+v*P
            U[j]=p[j]+c*H[j]-A*B-v*NN[j];
        }
        return 1;
    }
    __device__ __noinline__ int through4(Gap&r,I ds){
        J4 rr=sq4(U[0])+sq4(U[1])+sq(L)*sq4(rate);
        if(rr.range().a>1.)return 2;
        if(rr.range().b>=1.)return 0;
        J4 pp=sq4(P[0])+sq4(P[1]);
        if(pp.range().b>=sq(m).a)return 0;
        J4 a=root4(sq(m)-pp),b=root4(sq(m)-rr),d=root4(one()-rr);
        J4 den=sq(m)-P[0]*U[0]-P[1]*U[1]+a*b;
        if(den.range().a<=0.)return 0;
        J4 K=(b-d)/a;
        J4 T0=-dm/(m*r.m)+(m-one())/m-K;
        J4 T1=K/den*(sq4(V[0])+sq4(V[1]));
        J4 pi[2],dev[2];
        for(int i=0;i<2;i++){
            dev[i]=T0*V[i]+T1*P[i];
            pi[i]=P[i]-((r.m-one())/r.m)*V[i]+dev[i];
        }
        J4 sqout=sq4(pi[0])+sq4(pi[1]);
        if(sqout.range().a>1.)return 2;
        if(sqout.range().b>=1.)return 0;
        J4 W=root4(one()-sqout);
        if(!(W.range().a>0.&&F.range().a>0.))return 0;
        J4 f=x/F,scale=one()+(A-c)/F;
        for(int i=0;i<2;i++){
            J4 entry=NN[i];
            if(i)entry=entry-s*t*W;
            J4 h=(f*entry+scale*dev[i])/W;
            J4 g=pi[i]/W;
            if(!row[i].set(h,g,ds))return -1;
        }
        return 1;
    }
};

