// Affine model in eight correlated shape/focal-length coordinates.
// Each operation encloses an interval constant, eight interval coefficients,
// and an absolute bound on terms of degree >=2 over the full unit cube.
struct AM {
    I c,g[8];
    double err;
    DX AM(I x=I()):c(x),err(0.){}
    DX double radius()const{
        double h=err;
        for(int j=0;j<8;j++)h=outsum(h,absmax(g[j]));
        return h;
    }
    DX I range()const{double h=radius();return c+I(-h,h);}
};
DX bool pos(const AM&x){return pos(x.range());}
DX AM operator-(const AM&u){
    AM a(-u.c);a.err=u.err;
    for(int j=0;j<8;j++)a.g[j]=-u.g[j];
    return a;
}
DX AM operator+(const AM&u,const AM&v){
    AM a(u.c+v.c);a.err=outsum(u.err,v.err);
    for(int j=0;j<8;j++)a.g[j]=u.g[j]+v.g[j];
    return a;
}
DX AM operator-(const AM&u,const AM&v){return u+(-v);}
DX AM operator*(const AM&u,const AM&v){
    AM a(u.c*v.c);
    a.err=outsum(outsum(outmul(absmax(u.c),v.err),outmul(absmax(v.c),u.err)),outmul(u.radius(),v.radius()));
    for(int j=0;j<8;j++)a.g[j]=u.c*v.g[j]+v.c*u.g[j];
    return a;
}
DX AM sq(const AM&u){
    AM a(sq(u.c));I b=I(2.)*u.c;
    double r=u.radius();
    a.err=outsum(outmul(absmax(b),u.err),outmul(r,r));
    for(int j=0;j<8;j++)a.g[j]=b*u.g[j];
    return a;
}
DX AM inverseAM(const AM&u){
    I win=u.range();
    if(!(win.a>0.||win.b<0.)){
        AM bad;bad.err=INFINITY;return bad;
    }
    AM a(I(1.)/u.c);I b=-sq(a.c);
    double r=u.radius();
    a.err=outmul(absmax(b),outsum(u.err,outmul(outmul(r,r),absmax(I(1.)/(u.c+I(-r,r))))));
    for(int j=0;j<8;j++)a.g[j]=b*u.g[j];
    return a;
}
DX AM operator/(const AM&u,const AM&v){return u*inverseAM(v);}
DX AM root(const AM&u){
    AM a(root(u.c));I b=I(.5)/a.c;
    double r=u.radius();
    double d=outmul(r,absmax(I(1.)/(a.c+root(u.c+I(-r,r)))));
    a.err=outmul(absmax(b),outsum(u.err,outmul(d,d)));
    for(int j=0;j<8;j++)a.g[j]=b*u.g[j];
    return a;
}

struct ApertureModel {
    AM c[4],t[3],f,delta;
    I gm[6];
    DX bool open(const double*x,const double*s){
        AM a(I(1.)),v;
        I ne[5]={1.,s[1],1.,s[4],1.};
        for(int i=0;i<6;i++)gm[i]=I(s[i]);
        for(int i=0;i<8;i++){
            AM z(loadI(x+18*i));
            for(int j=0;j<8;j++)z.g[j]=loadI(x+18*i+2+2*j);
            if(i<3)c[i]=z;
            else if(i<6)t[i-3]=z;
            else if(i==6)delta=z;
            else f=z;
        }
        for(int j=0;j<3;j++){
            v=v-AM(ne[j+1]-ne[j])*c[j]*a;a=a+t[j]*v/AM(ne[j+1]);
        }
        if(!pos(f)||!pos(a))return false;
        c[3]=(v+AM(I(1.))/f)/(AM(I(1.)-ne[3])*a);
        return true;
    }
};

