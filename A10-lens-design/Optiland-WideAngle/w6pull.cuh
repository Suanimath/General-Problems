// Reverse propagation of an actual spherical lens and its implicit stop aim.
// Slots follow w6ray.cuh. 5 is skipped. 6 is the shared surface and stop.
// Independent analytic pullback uses optical momenta, not direction cosines.
constexpr int WPGR=89,WPN=NZ+48;
struct WPTape{ XVec X,P; double s,b; };
DEV bool wpMaterial(int j){return (j&1)||j==6;}
DEV int wpPre(int j,int w){return 3*((j-1)>>1)+w;}
DEV void wpCopy(const Lens&L,XLens&s){
    for(int i=0;i<24;i++)s.n[i]=L.n[i];
    for(int i=0;i<15;i++){
        int j=i>=5?i+1:i;
        s.c[i]=L.a[j];s.g[i]=L.a[j+16];s.im[i]=j&1?-1:j>>1;
    }
    s.stop=5;s.count=15;s.rad=L.a[32];s.A=L.a[35];s.B=L.a[36];
}
DEV XVec wpZ(double t){return {0.,0.,t};}
// At fixed ray endpoints the differential of phase has two direct
// terms: -b*|X|^2*dc/2 and Qz*dg.  The moving sensor intercept cancels
// the first term in d(p_xy dot [x-x_chief]) in the OPD definition.
DEV void wpBack(const Lens&L,int j,int w,const WPTape&k,XVec&rx,XVec&rp,
            double op,double la,double*g){
    double c=L.a[j];
    double h=.5*k.X.dot(k.X);
    XVec N=wpZ(1.)-k.X*c;
    XVec Q=k.P+N*k.b;
    double dn=N.dot(rp)/N.dot(Q);
    XVec r=rp-Q*dn;
    g[16+j]+=op*Q.z-rx.z;
    if(!(j&1)){
        int n=3*(j>>1)+w;
        g[37+n]+=L.n[n]*dn;
    }
    double ac=0.;
    if(wpMaterial(j)){
        int n=wpPre(j,w);
        double m=L.n[n],alpha=L.al[n];
        g[37+n]+=k.s*(op*m-.5*la*alpha);
        g[61+n]-=.5*la*m*k.s;
        ac=-.5*la*m*alpha;
    }
    rx=rx-r*(c*k.b);
    double p=(rx.dot(k.P)+ac)/N.dot(k.P);
    g[j]+=h*(p-op*k.b)-k.b*r.dot(k.X);
    rx=rx-N*p;
    rp=r+rx*k.s;
}
// role -1 is a sample with (log-amplitude,phase) pullback a,b.
// role 0 is the chief with (height,OPL) a,b. roles 1..4 use a on width.
__device__ __noinline__ bool wpReverse(const Lens&L,const Ref&ref,int band,double u,double v,int role,
                  double a,double b,double*g){
    double sn,cs;sincos(PI/180.*(band/3)*10.,&sn,&cs);
    int w=band%3,it=0;
    XLens s;wpCopy(L,s);
    XState q;
    if(!xAim(s,w,XVec{0.,sn,cs},L.a[32]*u,L.a[32]*v,q,it))return false;
    XState ax={{1.,0.,0.},{}},ay={{0.,1.,0.},{}};
    WPTape tape[16];
    #pragma unroll 1
    for(int j=0;j<16;j++)if(j!=5){
        double c=L.a[j],n=(j&1)?1.:L.n[3*(j>>1)+w];
        XVec P=q.p;XStep k;
        if(!xStep(q,c,n,0.,k,j!=0))return false;
        if(j<=6){
            XSec f;
            if(!f.set(P,k,k,n))return false;
            f.step(ax,c,false);f.step(ay,c,false);
        }
        tape[j]={q.x,P,k.t,k.b};
        q.x.z-=L.a[j+16];
    }
    double t=-q.x.z/q.p.z;
    if(!(t>0.))return false;
    XVec x=q.x+q.p*t,rx={},rp={};
    double op=0.,la=0.;
    if(role<0){
        la=a;op=b*(2.*PI/ref.wl);
        XVec d={x.x,x.y-ref.Y,0.},m={q.p.x,q.p.y,0.};
        double z=d.dot(m);
        double d2=d.dot(d)-z*z,D=sqrt(ref.R*ref.R-d2),F=d2/(ref.R+D);
        if(!(D>0.))return false;
        rx=(d-m*z)*(op/D);
        rp=d*(-op*(1.+z/D));
        double dr=-op*F/D;
        g[85]+=dr*L.xp/ref.R;
        g[86]+=op*m.y-rx.y+dr*ref.Y/ref.R;
        g[87]-=op;
        g[88]+=1.;
    }else if(role==0){
        op=b;
        rx={b*q.p.x,a+b*q.p.y,0.};
    }else if(role<=2)rp.y=role==1?a:-a;
    else rp.x=role==3?a:-a;
    rx.z=-rx.dot(q.p)/q.p.z;
    rp=rp+rx*t;
    #pragma unroll 1
    for(int j=15;j>=0;j--)if(j!=5)wpBack(L,j,w,tape[j],rx,rp,op,la,g);
    // Implicit stop condition at fixed normalized pupil coordinate.
    // J^T lambda = - gradient w.r.t. the entrance intercept.
    double det=ax.x.x*ay.x.y-ax.x.y*ay.x.x;
    if(!(fabs(det)>1.e-14))return false;
    XVec l={(ax.x.y*rx.y-ay.x.y*rx.x)/det,(ay.x.x*rx.x-ax.x.x*rx.y)/det,0.};
    g[32]-=u*l.x+v*l.y;
    XVec p={};
    #pragma unroll 1
    for(int j=6;j>=0;j--)if(j!=5)wpBack(L,j,w,tape[j],l,p,0.,0.,g);
    return isfinite(rx.x+rx.y+g[32]+g[85]) &&
           fabs(l.x+rx.x)+fabs(l.y+rx.y)<2.e-10*(1.+fabs(rx.x)+fabs(rx.y));
}
KERNEL void wpSamples(const Lens*L,const Ref*r,int n,int start,const double2*grad,
                   int component,double*out,int*invalid){
    int band=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x+start;
    int j=band*(n*n/2)+i;
    const double2 a=grad[j];
    double g[WPGR]={};
    if(a.x!=0.||a.y!=0.){
        double x=2.*(i%(n/2)+n/2)/(n-1.)-1.,y=2.*(i/(n/2))/(n-1.)-1.;
        if(!wpReverse(*L,r[band],band,x,y,-1,component==2?0.:a.x,component==1?0.:a.y,g))
             atomicAdd(invalid,1);
    }
    // Compact the adjoints without atomic sums.
    for(int k=0;k<WPGR;k++){
        double z=sumwarp(g[k]);
        if(!(threadIdx.x&31))out[(j>>5)*WPGR+k]=z;
    }
}
KERNEL void wpAccumulate(int n,const double*part,double*out){
   int k=blockIdx.x,band=blockIdx.y,t=threadIdx.x,m=n*n/64;
   double s=0.;
   for(int i=t;i<m;i+=blockDim.x)s+=part[(band*m+i)*WPGR+k];
   double z=sumblock(s);
   if(!t)out[band*WPGR+k]=z;
}
KERNEL void wpCardinal(const Lens*L,const Ref*r,const Back*adj,int component,
                       double*all,int*invalid){
   int band=blockIdx.x,role=threadIdx.x;
   double*g=all+band*WPGR;
   double tmp[WPGR]={};
   if(role<5&&component!=1){
       const Back&a=adj[band];
       double dx=role==3?1.:role==4?-1.:0.,dy=role==1?1.:role==2?-1.:0.;
       double w=role==0?g[86]:0.,b=role==0?g[87]:0.;
       if(component==0||component==3)w+=!role?a.dY:role<3?a.dYw:a.dXw;
       if(!wpReverse(*L,r[band],band,dx,dy,role,w,b,tmp))atomicAdd(invalid,1);
   }
   for(int k=0;k<NV;k++){
        double v=sumwarp(tmp[k]);
        if(!role)g[k]+=v;
   }
}

// Chart differential. Analytic updates of EFL constraint, real stop
// radius and exit pupil. No geometry or material perturbation here.
KERNEL void wpChart(const Lens*L,const double*all,double*per,double*total){
    int i=blockIdx.x,t=threadIdx.x;
    double g=0.;
    if(t<12){
        const double*z=all+t*WPGR;
        int u=0,v=14;
        double A=1.,C=0.,n=1.,X=0.,U=1.;
        double dA=0.,dC=0.,dn=0.,dX=0.,dU=0.;
        if(i>=NZ)g=z[37+i-NZ];
        #pragma unroll 1
        for(int j=0;j<16;j++)if(j!=5){
            double m=(j&1)?1.:L->n[3*(j>>1)+1];
            double dm=(!(j&1)&&i==NZ+3*(j>>1)+1)?1.:0.;
            double c=L->a[j],dg=i==v++?1.:0.,dc;
            if(j<15)dc=i==u++?.01:0.;
            else dc=(dC+c*A*dn)/((1.-n)*A)-c*dA/A;
            double k=(m-n)*c,d=(dm-dn)*c+(m-n)*dc;
            double tau=L->a[16+j]/m,dt=(dg-tau*dm)/m;
            g+=dc*z[j]+dg*z[16+j];
            C-=k*A;dC-=k*dA+d*A;
            if(j==6)g+=z[32]*dA*ef/(2.*fn);
            if(j>=6){
                U-=k*X;dU-=k*dX+d*X;
                X+=tau*U;dX+=tau*dU+dt*U;
            }
            A+=tau*C;dA+=tau*dC+dt*C;n=m;dn=dm;
        }
        g+=z[85]*(X*dU-U*dX)/(U*U);
        per[t*WPN+i]=g;
    }
    g=sumwarp(g);
    if(!t)total[i]=g;
}
KERNEL void wpMove(const Lens*L,int key,double h,Lens*out,double*step,int side){
    double z[NZ];encode(*L,z);
    Lens v=*L;
    for(int i=0;i<WPN;i++){
        double f=(i<NZ?1.:i<NZ+24?.012:.15);
        double r=h*(key>=0?(key==i?1.:0.):f*sin((2.873-key)*(i+1)*1.413));
        if(!side)step[i]=r;
        r=side?-r:r;
        if(i<NZ)z[i]+=r;
        else if(i<NZ+24)v.n[i-NZ]+=r;
        else v.al[i-NZ-24]+=r;
    }
    chart(v,z);*out=v;
}
KERNEL void wpTest(const double*step,const double*grad,const Objective*F,double*out){
    int i=threadIdx.x;
    double y=sumblock(i<WPN?step[i]*grad[i]:0.);
    if(!i){
        double f=.5*(F[0].v-F[1].v);
        out[0]=F[0].v;out[1]=F[1].v;out[2]=f;out[3]=y;out[4]=fabs(f-y);
        out[5]=out[4]/fmax(1.e-22,fmax(fabs(f),fabs(y)));
    }
}
KERNEL void wpCombine(const double*direct,const double*pieces,double*out){
    int i=threadIdx.x;
    if(i>=WPN)return;
    out[i]=fabs(direct[i]-pieces[i]-pieces[WPN+i]-pieces[2*WPN+i]);
}

