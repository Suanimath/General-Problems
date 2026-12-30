// Inverse construction of the leading irradiance roll-off of the two
// absorbing lenses that precede the stop. These equations concern d only.
struct Taper {
    double F1,F3,K3;
    DEV void measure(const WP&q,const Lens&v){
        constexpr double a=ef/(2.*fn);
        double n=v.n[7],t=v.a[20],r=q.F.a*a,u=q.F.c*a/n,w=1./(n*q.F.a);
        F3=v.a[6]*r*r-v.a[4]*sq(r-t*u)+t*u*u;
        K3=t*w*(v.a[4]*(r-t*u)+u);
        F1=first(v);
    }
    DEV static double first(const Lens&v){
        constexpr double a=ef/(2.*fn);
        double t=v.a[16],u=-(1.-1./v.n[1])*a*v.a[0];
        return v.a[1]*sq(a+t*u)-v.a[0]*a*a+t*u*u;
    }
    HDEV bool set(const WP&f,const Lens&o,Lens&v,double m)const{
        // For fixed m, the d-line shear on leaving the E3--E4 joint
        // is independent of the joint curvature. Restore both tensor moments.
        WP g=f;
        double shear,de,pe,le;
        v.a[5]=v.a[6]=0.;
        if(!g.map(o,v,m,shear,de,pe,le))return false;
        double n=v.n[7],t=v.a[20],a=ef/(2.*fn),s=m*f.F.a*a;
        double U=(shear*f.F.a+f.F.c/m)*a/n;
        double u1=(v.n[10]-n)*s/n;
        double w=1./(n*f.F.a*m),k=K3/(t*w);
        double d=s*s+(s+k*t)*u1;
        if(!(fabs(d)>1.e-6))return false;
        double c=(F3+k*s-(s+k*t)*U)/d,u=U+u1*c;
        if(!(fabs(s-t*u)>1.e-3))return false;
        v.a[4]=(k-u)/(s-t*u);
        v.a[5]=v.a[6]=c;
        return fabs(v.a[4])<.12&&c>.04&&c<.251;
    }
    HDEV int solve(const WP&f,const Lens&o,Lens&v,double m,int mode,double*roots)const{
        if(!mode){roots[0]=0.;return 1;}
        double z[3];
        for(int i=0;i<3;i++){
            WP q=f;q.translate(4.*(i-1));
            double h,d,p,l;
            if(!q.map(o,v,m,h,d,p,l))return 0;
            z[i]=mode==1?q.slip*p:sq(q.slip)*(first(v)-F1);
        }
        double c=z[1],b=.5*(z[2]-z[0]),a=.5*(z[2]+z[0])-c;
        double scale=fmax(fabs(c),fmax(fabs(b),fabs(a)));
        if(!(scale>1.e-17))return 0;
        a/=scale;b/=scale;c/=scale;
        if(fabs(a)<1.e-12){
            if(!(fabs(b)>1.e-13))return 0;
            roots[0]=-4.*c/b;return 1;
        }
        double d=fma(-4.*a,c,b*b);
        if(!(d>=0.))return 0;
        double h=-.5*(b+copysign(sqrt(d),b));
        roots[0]=4.*h/a;
        if(h==0.||d==0.)return 1;
        roots[1]=4.*c/h;return 2;
    }
};
KERNEL void taperScan(const Lens*src,const Lens*dest,int count,int off,unsigned salt,
   double lo,double hi,int mode,int wide,double reward,int*stats,double*rows,Lens*bank,double*check){
    int id=off+blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    double*r=rows+2*id*WHD;r[0]=r[1]=r[WHD]=r[WHD+1]=1.e60;
    const Lens&o=*src;Lens v=id?*dest:o;
    WP f;f.init(o);
    Taper old;old.measure(f,o);
    Taper target=old;
    unsigned rng=(id+11u)*403123u+salt*197119u+1127u;
    whrand(rng);whrand(rng);
    int ns[WHK]={};ns[0]=1;
    double m=1.,delta=0.,step=0.,slope=0.;
    if(id){
        delta=lo+(hi-lo)*whrand(rng);
        double base[]={.0004,.002,.006,.019,.055,.13,.4,.75};
        step=base[(id-1)%8]*(wide?1.:.26)+.17*fabs(delta);
        double fraction=.29+1.02*whrand(rng);
        double h=delta*(old.F1+old.F3);
        target.F1+=h*(1.-fraction);target.F3+=h*fraction;
        m+=h*fraction/(2.*old.F3)*(.1+.98*whrand(rng))+.046*step*(2.*whrand(rng)-1.);
        // Change slope and aperture moments together, with a free signed part.
        target.K3+=step*.14*(2.*whrand(rng)-1.)-.25*h*fraction*whrand(rng);
        double shift=3.*step*(1.-2.*whrand(rng));
        double t=whrand(rng);
        v.a[16]=2.00006+.7*step*t*t;
        t=whrand(rng);v.a[20]=2.00006+.8*step*t*t;
        v.a[18]=fmax(2.00006,o.a[18]+3.*step*(whrand(rng)-.4));
        v.a[19]=fmax(.00033,o.a[19]+3.5*step*(whrand(rng)-.65));
        v.a[17]=f.a-v.a[16]-v.a[18]-v.a[19]-v.a[20]-shift;
        if(!(v.a[17]>.65))return;
        t=whrand(rng);v.a[24]=2.00006+.36*step*t*t;
        t=whrand(rng);v.a[23]=.00031+(o.a[23]-.00031)*exp(-2.*step)+.44*step*t*t*t;
        v.a[25]=fmax(.00031,o.a[25]+2.1*step*(whrand(rng)-.36));
        v.a[26]=fmax(2.00006,o.a[26]+3.*step*(whrand(rng)-.5));
        v.a[22]=f.g-v.a[23]-v.a[24]-v.a[25]-v.a[26]+shift;
        if(!(v.a[22]>2.00006))return;
        v.a[8]=(o.n[13]-1.)/(v.n[13]-1.)*o.a[8]+.027*step*(2.*whrand(rng)-1.);
        v.a[9]=(o.n[13]-1.)/(v.n[13]-1.)*o.a[9]+.035*step*(2.*whrand(rng)-1.);
        slope=whrand(rng);
    }
    if(!target.set(f,o,v,m))return;
    // Allow E2 rear and E3 front part of the common bend.
    if(id)v.a[3]=o.a[3]+slope*(v.a[4]-o.a[4])+.026*step*(2.*whrand(rng)-1.);
    double ans[2],best=1.e55;
    int num=target.solve(f,o,v,m,mode,ans);
    ns[1]=num>0;ns[2]=num;ns[3]=num>1;
    #pragma unroll 1
    for(int i=0;i<num;i++){
        if(!(fabs(ans[i])<25.))continue;
        WP mod=f;mod.translate(ans[i]);
        double sh,e,p,l;
        if(!mod.map(o,v,m,sh,e,p,l))continue;
        double z[NZ];encode(v,z);chart(v,z);
        WP g;g.init(v);
        Taper h;h.measure(g,v);
        double d=fmax(fabs(h.F3-target.F3),fabs(h.K3-target.K3));
        if(mode==2)d=fmax(d,fabs(h.F1-target.F1));
        if(mode==1)d=fmax(d,fabs(p));
        d=fmax(d,fmax(fabs(l),fmax(e,fabs(v.a[32]-m*o.a[32]))));
        if(!id){
            for(int j=0;j<=32;j++)d=fmax(d,fabs(v.a[j]-o.a[j]));
            best=fmin(best,d);continue;
        }
        if(!(d<2.e-8))continue;
        ns[4]++;
        if(!(fabs(v.a[0])<.085&&fabs(v.a[1])<.09&&fabs(v.a[2])<.156&&
                fabs(v.a[7])<.186&&fabs(v.a[8])<.168&&fabs(v.a[9])<.19&&fabs(v.a[10])<.199))continue;
        ns[5]++;
        if(v.a[16]+sag(v.a[1],11.)-sag(v.a[0],11.)<0.)continue;
        if(v.a[18]+sag(v.a[3],6.)-sag(v.a[2],6.)<0.)continue;
        ns[6]++;
        double q[9];
        if(!pupilTest(v,q,ns[7],ns[8]))continue;
        ns[9]++;
        if(!(q[1]>-.10&&q[2]>-.70&&q[3]<.075&&q[0]<.4))continue;
        ns[10]++;
        double *y=r+i*WHD;
        y[0]=sq(q[0])+sq(.48*fmin(q[1],0.))+sq(.09*fmin(q[2],0.))+sq(1.6*fmax(q[3]-.019999,0.))+sq(.68*p);
        y[1]=y[0]+reward*q[7];
        for(int j=0;j<9;j++)y[2+j]=q[j];
        y[11]=m;y[12]=h.F1;y[13]=h.F3;y[14]=h.K3;y[15]=d;y[16]=p;y[17]=ans[i];
        bank[2*id+i]=v;
    }
    if(!id){check[0]=best;check[1]=old.F1;check[2]=old.F3;check[3]=old.K3;}
    for(int i=0;i<WHK;i++)if(ns[i])atomicAdd(stats+i,ns[i]);
}
