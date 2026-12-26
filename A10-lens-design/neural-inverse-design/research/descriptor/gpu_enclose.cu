// Continuous field/pupil check for a fixed prescription. All interval
// endpoints, including the square roots and inverses, round outwards.
// No trigonometry, fused contraction, approximated reciprocals or fast math.
#define DI __device__ __forceinline__
struct I {
    double l,h;
    DI I(double x=0.):l(x),h(x){}
    DI I(double a,double b):l(a),h(b){}
    DI I operator-()const{return I(-h,-l);}
};
DI bool ok(I a){return isfinite(a.l)&&isfinite(a.h)&&a.l<=a.h;}
DI bool pos(I a){return ok(a)&&a.l>0.;}
DI double mag(I a){return fmax(-a.l,a.h);}
DI I operator+(I a,I b){return I(__dadd_rd(a.l,b.l),__dadd_ru(a.h,b.h));}
DI I operator-(I a,I b){return a+(-b);}
DI I operator*(I a,I b){
    return I(fmin(fmin(__dmul_rd(a.l,b.l),__dmul_rd(a.l,b.h)),
                  fmin(__dmul_rd(a.h,b.l),__dmul_rd(a.h,b.h))),
             fmax(fmax(__dmul_ru(a.l,b.l),__dmul_ru(a.l,b.h)),
                  fmax(__dmul_ru(a.h,b.l),__dmul_ru(a.h,b.h))));
}
DI I sq(I a){
    double b=mag(a),m=fmax(0.,fmax(a.l,-a.h));
    return I(__dmul_rd(m,m),__dmul_ru(b,b));
}
DI I rec(I a){
    if(!(a.l>0.||a.h<0.))return I(1./0.,-1./0.);
    return I(__ddiv_rd(1.,a.h),__ddiv_ru(1.,a.l));
}
DI I operator/(I a,I b){return a*rec(b);}
DI I root(I a){return I(__dsqrt_rd(a.l),__dsqrt_ru(a.h));}
DI I meet(I a,I b){
    if(!ok(a)||!ok(b))return I(1./0.,-1./0.);
    return I(fmax(a.l,b.l),fmin(a.h,b.h));
}
DI I symmetric(double v){return I(-v,v);}
struct V {
    I x,y,t; // derivatives w.r.t. normalized x, y and tan(field)
    DI V(I a=I(),I b=I(),I c=I()):x(a),y(b),t(c){}
};
DI V operator+(V a,V b){return V(a.x+b.x,a.y+b.y,a.t+b.t);}
DI V operator-(V a,V b){return V(a.x-b.x,a.y-b.y,a.t-b.t);}
DI V operator*(I r,V a){return V(r*a.x,r*a.y,r*a.t);}
DI bool ok(V a){return ok(a.x)&&ok(a.y)&&ok(a.t);}
DI V meet(V a,V b){return V(meet(a.x,b.x),meet(a.y,b.y),meet(a.t,b.t));}
DI void grad(I *p,V a){p[0]=a.x;p[1]=a.y;p[2]=a.t;}
struct J {
    I c; V d; // exact central value enclosure and gradient over the entire box
    DI J(I a=I(),V b=V()):c(a),d(b){}
};
DI J operator+(J a,J b){return J(a.c+b.c,a.d+b.d);}
DI J operator-(J a,J b){return J(a.c-b.c,a.d-b.d);}
DI J operator*(I a,J b){return J(a*b.c,a*b.d);}
DI bool ok(J a){return ok(a.c)&&ok(a.d);}
struct Box {double x,y,t,hx,hy,ht;};
DI I span(J a,const Box &b){
    if(!ok(a))return I(1./0.,-1./0.);
    double u=__dmul_ru(mag(a.d.x),b.hx);
    u=__dadd_ru(u,__dmul_ru(mag(a.d.y),b.hy));
    u=__dadd_ru(u,__dmul_ru(mag(a.d.t),b.ht));
    return a.c+symmetric(u);
}
DI J norms(J a,J b,I A,I B){return J(sq(a.c)+sq(b.c),I(2.)*(A*a.d+B*b.d));}
DI J dot(J a,J b,J c,J d,I A,I B,I C,I D){
    return J(a.c*c.c+b.c*d.c,A*c.d+C*a.d+B*d.d+D*b.d);
}
// Any nonnegative multiplier is valid. Nearest arithmetic chooses one;
// the actual upper bound uses only directed-rounding interval operations.
DI I height(J a,J constraint,I limit,const Box &b){
    double x=constraint.d.x.l+constraint.d.x.h,y=constraint.d.y.l+constraint.d.y.h;
    double u=a.d.x.l+a.d.x.h,v=a.d.y.l+a.d.y.h;
    double denom=x*x+y*y;
    double m=(denom>1.e-20)?fmax(0.,(x*u+y*v)/denom):0.;
    I h=span(a,b);
    if(!ok(h)||!isfinite(m))return h;
    I t=span(a-I(m)*constraint,b)+I(m)*limit;
    if(ok(t))h.h=fmin(t.h,h.h);
    return h;
}

struct Model {
    I c[11],d[11],n[3][11],ep,back,f,stop,mag0;
};
extern "C" __global__ void optics(const double *p,Model *m,int *status){
    if(threadIdx.x||blockIdx.x)return;
    *status=1;
    I a(1.),b(0.),c(0.),d(1.),n(1.);
    for(int i=0;i<11;++i){
        I k=m->c[i]=(i==5)?I(0.):rec(I(p[i]));
        I gap=m->d[i]=I(p[11+i]);
        for(int j=0;j<3;++j)m->n[j][i]=I(p[22+11*j+i]);
        I np=m->n[0][i];
        if(!ok(k)||!pos(np)||!ok(gap))return;
        if(i==5){
            if(!pos(a)&&!pos(-a))return;
            m->ep=b/a; m->mag0=a*I(p[55]);
        }
        I power=k*(np-n);
        c=c-a*power;d=d-b*power;
        if(i==10){
            if(!pos(-c))return;
            m->back=-a/c;m->f=-rec(c);
            if(p[56]==0.)m->d[i]=m->back;
        }
        a=a+(gap/np)*c;b=b+(gap/np)*d;n=np;
    }
    if(!ok(m->ep)||!pos(m->d[10])||!pos(m->f))return;
    *status=0;
}
DI I sag(I k,I r){
    I u=k*r;
    return (u*r)/(I(1.)+root(I(1.)-sq(u)));
}
// Fixed apertures include the extra 0.6 percent radial margin. The analytic
// overlap test uses one outside radius per cemented or single-element group.
extern "C" __global__ void mechanics(const Model *m,const double *limits,
                     I *gaps,int *status){
    if(threadIdx.x||blockIdx.x)return;
    *status=1;
    double r[11];
    for(int i=0;i<11;++i)r[i]=limits[i];
    r[0]=r[1]=fmax(r[0],r[1]);
    r[2]=r[3]=r[4]=fmax(r[2],fmax(r[3],r[4]));
    r[6]=r[7]=r[8]=fmax(r[6],fmax(r[7],r[8]));
    r[9]=r[10]=fmax(r[9],r[10]);
    r[5]=fmax(r[5],fmax(r[4],r[6]));
    for(int i=0;i<11;++i){
        if(!(isfinite(r[i])&&r[i]>0.&&mag(m->c[i]*I(r[i]))<1.))return;
    }
    *status=0;
    for(int i=0;i<10;++i){
        I radius(fmin(r[i],r[i+1]));
        I axis=m->d[i],edge=axis+sag(m->c[i+1],radius)-sag(m->c[i],radius);
        gaps[i]=I(fmin(axis.l,edge.l),fmin(axis.h,edge.h));
        if(!pos(axis)||!pos(edge))*status=2;
    }
}

DI int mapping(J x,J y,J a,J b,I A,I B,J S,const Box &box,const Model *m,double radius){
    // A single sign applies throughout the domain. Check positive definite
    // symmetric part after orienting by the sign of the d-line magnification.
    double sg=m->mag0.l>0.?1.:-1.;
    I xx=I(sg)*a.d.x,yy=I(sg)*b.d.y,xy=a.d.y+b.d.x;
    if(!pos(xx)||!pos(yy)||!pos(I(4.)*xx*yy-sq(xy)))return 81;
    if(span(S,box).h>=sq(I(radius)).l){
        // On the circular boundary p.p=R². Remove a fixed multiple of this
        // invariant before taking a range to avoid a radial dependency error.
        I beta=m->mag0;
        I X=span(x,box),Y=span(y,box);
        J r=a-beta*x,s=b-beta*y;
        I U=span(r,box),Vv=span(s,box);
        J rho=dot(x,y,r,s,X,Y,U,Vv);
        I projection=I(sg)*(span(rho,box)+beta*sq(I(radius)));
        if(!pos(projection-I(radius)*root(m->stop)))return 82;
    }
    return 0;
}


// mode -1 returns the on-axis d-line stop radius squared. 0 and 1 certify
// nominal and physical apertures. 2 returns point enclosures for validation.
__device__ int certify(const Model *m, int color, int mode, const Box &b, double radius,
                       double epd2, const double *lim, I *debug, double *metrics){
    J x(I(b.x),V(I(1.),I(),I())),y(I(b.y),V(I(),I(1.),I()));
    J t(I(b.t),V(I(),I(),I(1.)));
    I T=span(t,b),X=span(x,b),Y=span(y,b);
    J S=norms(x,y,X,Y);
    I r2=sq(I(radius));
    if(!ok(span(S,b)))return 90;
    if(mode>=0&&mode<2&&(sq(X)+sq(Y)).l>r2.h)return -1;
    I rho(epd2);
    J a=rho*x, f=rho*y-m->ep*t;
    J u;
    I w0=rec(root(I(1.)+sq(t.c))),W=rec(root(I(1.)+sq(T)));
    I ww=W*sq(W);
    J w(w0,(-T*ww)*t.d),v(t.c*w0,ww*t.d);
    I n(1.);
    J previous;
    J H[5];
    double gap=1.e20,worst=1.e20;
    I U=I(0.),Vv=T*W;
    J aperture=S;
    I limit=r2;
    double tight=1.e20;
    #pragma unroll 1
    for(int i=0;i<11;++i){
        I k=m->c[i],d=m->d[i],np=m->n[color][i],delta=sq(np)-sq(n);
        I A=span(a,b),B=span(f,b);
        if(!ok(A)||!ok(B)||!ok(U)||!ok(Vv)||!pos(W)||!pos(np))return 100+i;
        if(i==5){
            J disk=norms(a,f,A,B);
            if(!ok(disk))return 112;
            if(mode<0){debug[0]=disk.c;return pos(disk.c)?0:113;}
            if(mode==1){
                int test=mapping(x,y,a,f,A,B,S,b,m,radius);
                if(test)return test;
                I range=span(disk,b);
                if(!ok(range))return 114;
                if(range.l>m->stop.h)return -2; // no accepted stop target
                aperture=disk;limit=m->stop;
                for(int j=0;j<5;++j){
                    I L=height(H[j],aperture,limit,b);
                    I slack=sq(I(lim[j]))-L*sq(I(503.)/I(500.));
                    if(!ok(L)||!pos(slack))return 60+j;
                    tight=fmin(tight,slack.l);
                }
            }
        }
        // a,f at the tangent plane. Let s be distance in units of momentum:
        // surface point (a+s*u, f+s*v, s*w), discriminant D.
        I L0=w.c-k*(a.c*u.c+f.c*v.c),L=W-k*(A*U+B*Vv);
        I Z0=sq(a.c)+sq(f.c),Z=sq(A)+sq(B);
        I power=sq(k*n);
        I D0=sq(L0)-power*Z0,D=sq(L)-power*Z;
        if(!pos(L)||!pos(D)||!pos(D+delta)||!pos(L0)||!pos(D0)||!pos(D0+delta))return 10+i;
        worst=fmin(worst,fmin(D.l,(D+delta).l));
        I r0=root(D0),r=root(D),q0=root(D0+delta),q=root(D+delta);
        I s0=k*Z0/(L0+r0),s=k*Z/(L+r);
        I P=A+s*U,Q=B+s*Vv;
        // Differentiate c*(|X|²+2s X.Q+s² n²)-2sw=0, using n constant.
        V ds=rec(r)*(k*(P*a.d+Q*f.d+s*(A*u.d+B*v.d))-s*w.d);
        J tau(s0,ds);
        s=meet(s,span(tau,b));
        if(!ok(s))return 120+i;
        J z(s0*w.c,s*w.d+W*ds);
        I Zs=meet(s*W,span(z,b)),cap=I(1.)-k*Zs;
        if(!ok(Zs)||!pos(cap))return 25+i;
        if(i){
            I advance=span(z-previous,b);
            if(!pos(advance))return 40+i;
            gap=fmin(gap,advance.l);
        }
        previous=z-J(d);
        J p(a.c+s0*u.c,a.d+s*u.d+U*ds);
        J h(f.c+s0*v.c,f.d+s*v.d+Vv*ds);
        P=meet(P,span(p,b));Q=meet(Q,span(h,b));
        if(!ok(P)||!ok(Q))return 140+i;
        J E=norms(p,h,P,Q);
        if(!ok(E))return 160+i;
        if(i<5&&mode==1)H[i]=E;
        else if(mode==1||mode==0){
            I e=height(E,aperture,limit,b);
            I spare=sq(I(lim[i]))-e*sq(I(503.)/I(500.));
            if(!ok(e)||!pos(spare))return 60+i;
            tight=fmin(tight,spare.l);
        }
        if(mode==2){
            debug[i]=span(E,b);
            if(i==5){
                debug[11]=P;debug[12]=Q;debug[13]=p.d.x*h.d.y-p.d.y*h.d.x;
                grad(debug+19,p.d);grad(debug+22,h.d);
            }
        }
        // r=L-c*n²*s, also r²=L²-c²*n²*|X|². Differentiate both.
        // The coefficient of ds must have the sign of -c.
        I g0=delta/(r0+q0),g=delta/(r+q);
        V dL=w.d-k*(U*a.d+Vv*f.d+A*u.d+B*v.d);
        V dr=meet(dL-(k*sq(n))*ds,rec(r)*(L*dL-power*(A*a.d+B*f.d)));
        if(!ok(dr))return 260+i;
        V dg=(-g/q)*dr;
        J un(u.c-k*g0*p.c,u.d-k*(g*p.d+P*dg));
        J vn(v.c-k*g0*h.c,v.d-k*(g*h.d+Q*dg));
        I Un=meet(U-k*g*P,span(un,b)),Vn=meet(Vv-k*g*Q,span(vn,b));
        if(!ok(Un)||!ok(Vn))return 180+i;
        I wz=w.c+g0*(I(1.)-k*z.c),Wz=W+g*cap;
        if(!pos(Wz)||!pos(wz))return 200+i;
        I normalization=sq(np)-sq(Un)-sq(Vn);
        if(pos(normalization))Wz=meet(Wz,root(normalization));
        if(!pos(Wz))return 220+i;
        V dw=(-rec(Wz))*(Un*un.d+Vn*vn.d);
        J wn(wz,dw);
        Wz=meet(Wz,span(wn,b));
        if(!pos(Wz))return 240+i;
        I l0=(d-z.c)/wz,l=(d-Zs)/Wz;
        V dl=(-rec(Wz))*(z.d+l*dw);
        a=J(p.c+l0*un.c,p.d+l*un.d+Un*dl);
        f=J(h.c+l0*vn.c,h.d+l*vn.d+Vn*dl);
        u=un;v=vn;w=wn;
        U=Un;Vv=Vn;W=Wz;n=np;
    }
    I tail=span(J()-previous,b);
    if(!pos(tail)||!ok(a)||!ok(f))return 52;
    if(mode==2){
        debug[14]=span(a,b);debug[15]=span(f,b);debug[16]=U;debug[17]=Vv;
        debug[18]=u.d.x*v.d.y-u.d.y*v.d.x;
        grad(debug+25,a.d);grad(debug+28,f.d);
        grad(debug+31,u.d);grad(debug+34,v.d);
    }
    metrics[0]=fmin(gap,tail.l);metrics[1]=worst;metrics[2]=tight;
    return 0;
}

extern "C" __global__ void axial(Model *m,double half,int *status){
    if(threadIdx.x||blockIdx.x)return;
    Box b={0.,1.,0.,0.,0.,0.};
    double tmp[3];
    *status=certify(m,0,-1,b,1.,half,nullptr,&m->stop,tmp);
}
// At a fixed depth, each index is a color / y half followed by 3*depth
// Morton bits. R and maxT are dyadic constants; all endpoints and half-widths
// are exact. Reflection x -> -x accounts for the other half of the pupil.
extern "C" __global__ void octants(const Model *m,const unsigned long long *keys,int count,
       int depth,int mode,double R,double maxT,double half,const double *lim,int *out,double *metrics){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    auto key=keys[i];
    int x=0,y=0,t=0,n=1<<depth;
    for(int j=0;j<depth;j++){
        x|=(int(key&1)<<j);y|=(int((key>>1)&1)<<j);t|=(int((key>>2)&1)<<j);
        key>>=3;
    }
    int color=int(key>>1);if(!(key&1))y-=n;
    double hn=.5/n;
    Box b={(2*x+1)*hn*R,(2*y+1)*hn*R,(2*t+1)*hn*maxT,hn*R,hn*R,hn*maxT};
    out[i]=certify(m,color,mode,b,R,half,lim,nullptr,metrics+3*i);
}
extern "C" __global__ void points(const Model *m,const double *p,int count,double half,double h,int *out,I *data){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    const double *u=p+4*i;
    Box b={u[0],u[1],u[2],h,h,h*.25};
    double tmp[3];
    out[i]=certify(m,int(u[3]),2,b,1.,half,nullptr,data+37*i,tmp);
}
extern "C" __global__ void sentinels(const double *p,int count,I *data){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    I a(p[2*i]),b(p[2*i+1]);
    I *o=data+5*i;
    o[0]=a+b;o[1]=a-b;o[2]=a*b;o[3]=a/b;o[4]=root(sq(a)+sq(b));
}

