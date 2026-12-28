// Polynomial inverse in x=U/(1+U), all coefficients stored as binary64
// intervals. Read raw as (glass,8,3,2) and basis as (glass,6,2).
struct Triple {
    I x,y,z;
    DX Triple(){}
    DX Triple(I a,I b,I c):x(a),y(b),z(c){}
};
DX Triple operator+(Triple a,Triple b){return Triple(a.x+b.x,a.y+b.y,a.z+b.z);}
DX Triple operator*(I r,Triple a){return Triple(r*a.x,r*a.y,r*a.z);}
DX Triple convert(const double*b,const double*col){
    I c=loadI(col),e=loadI(col+2),h=loadI(col+4);
    I v=e*loadI(b),z=(h-loadI(b+2)*e)*loadI(b)*loadI(b+4);
    return Triple(v-z,loadI(b+6)*z,c-loadI(b+8)*v-loadI(b+10)*z);
}
DX Triple minor2(Triple v,Triple w,Triple a){
    I T=v.x*w.z-v.z*w.x,B=w.y*v.z-w.z*v.y;
    return Triple(T,B,a.x*B+a.y*T+a.z*(w.x*v.y-v.x*w.y));
}
DX void storeI(double*p,I a){p[0]=a.a;p[1]=a.b;}
DX I interp(I a,I b,double x){return (I(1.)-I(x))*a+I(x)*b;}
DX I linear(const double*p,I x){
    I a=loadI(p),b=loadI(p+2);
    I c=interp(a,b,x.a),d=interp(a,b,x.b);
    return I(fmin(c.a,d.a),fmax(c.b,d.b));
}
DX I cubicHull(I a,I b,I c) {
    return I(fmin(a.a,fmin(b.a,c.a)),fmax(a.b,fmax(b.b,c.b)));
}
DX I quadratic(const double*p,I x){
    I a=loadI(p),b=loadI(p+2),c=loadI(p+4);
    I y=interp(a,b,x.a),z=interp(b,c,x.a),u=interp(a,b,x.b),v=interp(b,c,x.b);
    return cubicHull(interp(y,z,x.a),interp(y,z,x.b),interp(u,v,x.b));
}
extern "C" __global__ void material(const double*raw,const double*basis,const int*pairs,
                                     int N,double*coef,int*status){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N)return;
    const double*b=basis+12*pairs[2*j];
    const double*r=raw+48*pairs[2*j+1];
    double*p=coef+38*j;
    Triple K=convert(b,r+12),L=convert(b,r+18),f=convert(b,r+24);
    Triple LL=convert(b,r+30),ff=convert(b,r+36),a=convert(b,r+42);
    if(!K.z.nz()){status[j]=1;return;}
    Triple v[2],w[2];
    for(int i=0;i<2;i++){
        Triple X=convert(b,r+6*i);
        I J=X.z/K.z,G=X.x-J*K.x,H=X.y-J*K.y;
        v[i]=J*L+(i?f:Triple());w[i]=J*LL+(i?ff:L);
        storeI(p+2*i,G);storeI(p+4+2*i,H);storeI(p+8+2*i,J);
        storeI(p+12+2*i,w[i].z);storeI(p+16+2*i,v[i].z);
    }
    Triple h=minor2(v[0],w[0],a);
    Triple k=I(.5)*(minor2(v[0],w[1],a)+minor2(v[1],w[0],a));
    Triple l=minor2(v[1],w[1],a);
    storeI(p+20,h.x);storeI(p+22,k.x);storeI(p+24,l.x);
    storeI(p+26,h.y);storeI(p+28,k.y);storeI(p+30,l.y);
    storeI(p+32,h.z);storeI(p+34,k.z);storeI(p+36,l.z);
    for(int i=0;i<19;i++)if(!loadI(p+2*i).valid()){status[j]=2;return;}
    status[j]=0;
}
struct Algebra {
    I x,r,G,H,J,E,Z,T,B,Y,C,MY;
    DX void eval(const double*p,I w){
        x=w;r=I(1.)-x;
        G=linear(p,x);H=linear(p+4,x);J=linear(p+8,x);
        E=linear(p+12,x);Z=linear(p+16,x);
        T=quadratic(p+20,x);B=quadratic(p+26,x);Y=quadratic(p+32,x);
        C=T*Y+(T-Y)*B;MY=x*E*Y;
    }
    DX int physical(I n,I m,I f,bool rev,int front){
        I e=T*E;
        // Singular instances are retained by the homogeneous tests. No
        // division of E,T,Y or C is performed for these necessary conditions.
        if((G*e).b<0.)return 1;
        if((C*e).b<0.)return 2;
        I p=(n*T-B)*E;
        if(rev?p.b<0.:p.a>0.)return 3;
        I q=(r*Z-J*E+(m-I(1.))/m*Z*J)*E;
        if(rev?q.a>0.:q.b<0.)return 4;
        I thick=(x*E*sq(Y)*f-I(2.)*T*C)*T*C;
        if(thick.b<0.)return 5;
        if(!front)return 0;
        I en=I(6.25)/f;
        if((MY*C).b<0.)return 6; // nonnegative curvature at tangent stop
        if(MY.maxsq()<(en*C).minsq()||MY.maxsq()<(en*B*T).minsq())return 7;
        // Lower bound on sin(3 degrees) from independent rational enclosure
        if(G.nz()&&C.maxsq()<(I(.052)*(C+B*Y)).minsq())return 8;
        // cap 0 must be real over the front mechanical radius, which covers
        // the second surface chief ray. t c0 = Y/T.
        if((I(.052)*Y).minsq()>((n+I(.052))*T).maxsq())return 9;
        return 0;
    }
    DX bool geometry(I f,I*out){
        if(!(MY.nz()&&E.nz()&&T.nz()&&C.nz()&&x.a>0.&&r.a>0.))return false;
        out[0]=C/(MY*f);out[1]=B*T/(MY*f);
        out[2]=r*Z/(x*E*f);out[3]=J/(x*f);
        out[4]=x*E*sq(Y)*f/(T*C);out[5]=x*G*E*f/(r*T);out[6]=x*f/r;
        for(int i=0;i<7;i++)if(!out[i].valid())return false;
        return true;
    }
};
extern "C" __global__ void screen(const double*p,const int*pairs,const int*ab,const double*gl,
                           const double*f,const int*pick,const double*dom,int N,int front,
                           int*flags,double*geom){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=N)return;
    int i=pick[j],l=pairs[2*i],m=pairs[2*i+1];
    Algebra q;
    q.eval(p+38*i,loadI(dom+2*j));
    int code=q.physical(I(gl[3*l+1]),I(gl[3*m+1]),loadI(f),ab[l]>ab[m],front);
    if(!code&&geom){
        I v[7];
        if(q.geometry(loadI(f),v))for(int k=0;k<7;k++)storeI(geom+14*j+2*k,v[k]);
        else code=-1;
    }
    flags[j]=code;
}
