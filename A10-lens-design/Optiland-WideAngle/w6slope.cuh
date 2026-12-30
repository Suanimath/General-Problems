// Pupil differential method: derivatives in normalized aperture coordinates.
// One lens per block, sixteen rays per field and wavelength. FP64 only.
constexpr int NR=8*31;
struct SlopePoint{
    Hit hit;
    double2 U,V,X,Y,Z;
};
DEV double2 Sg(double us,double ut,double vu,double vv,double x,double y){
    return make_double2(us*x+ut*y,vu*x+vv*y);
}
// SLOPE_SHOOT
DEV double sAxis(double2 x,int axis){return axis?x.x:x.y;}
DEV double slopePhi(const SlopePoint&r,const SlopePoint&chief,double xp,int axis,bool plain=false){
    // First variation at a fixed sensor, with wavefront tilted by the chief.
    double x=r.hit.x,y=r.hit.y-chief.hit.y,u=r.hit.u,v=r.hit.v;
    double du=sAxis(r.U,axis),dv=sAxis(r.V,axis),dx=sAxis(r.X,axis),dy=sAxis(r.Y,axis);
    double p=x*u+y*v,a=x*du+y*dv;
    if(plain)return axis?x:y;
    double D=sqrt(xp*xp+sq(chief.hit.y)-x*x-y*y+p*p);
    return -a+(x*dx+y*dy-p*(a+u*dx+v*dy))/D;
}
DEV void sLocate(int p,double&u,double&v){
    if(p>=6){
        double r=sqrt(.5+(p>=11?1.:-1.)*.28867513459481288225);
        double t=((p-6)%5+.5)*PI/5.;
        u=r*sin(t);v=r*cos(t);
    }else{
        u=p==3?1.:p>=4?.7071067811865475244:0.;
        v=p==1?1.:p==2?-1.:p==4?.7071067811865475244:p==5?-.7071067811865475244:0.;
    }
}
DEV double sRim(int p){
    // Symmetric trapezoid for the full circle. Rays 1 and 2 are on the meridian.
    return p<=2?.125:.25;
}
__device__ int slopeMode=0;
KERNEL void modeSlope(int m){slopeMode=m;}
KERNEL void fan(const Lens*Ls,Env*E,SlopePoint*out){
    int b=blockIdx.x,i=threadIdx.x;
    const Lens &L=Ls[b];
    Env &env=E[b];
    bool interior=i<192;
    int p=i%16,group=i/16,j=i-192;
    double x=0.,y=0.;
    bool used=interior||j<ND;
    double a=interior?(group/3)*10.:used?fdeg(j):0.;
    int w=interior?group%3:1;
    if(interior)sLocate(p,x,y);
    double h[16]={},walk=1.e4;int k=0;
    SlopePoint q={};
    bool ok=used&&sShoot(L,w,a,x,y,q,h,walk,k);
    if(used&&!ok)atomicAdd(&env.bad,1);
    if(interior)out[b*192+i]=q;
    else if(used)env.dist[j]=ok?q.hit.y/(ef*tan(PI/180.*a))-1.:3.;
    if(interior)for(int t=0;t<16;t++){
        double m=maxwarp(ok?h[t]:0.);
        if((i&31)==0)maxpos(env.h+t,m);
    }
    double t=maxwarp(ok?1024.-walk:0.);
    if((i&31)==0)maxpos(&env.walk,t);
    double s=sumwarp(k);
    if((i&31)==0)atomicAdd(&env.reps,(int)s);
}
// Evaluate each color first. The score adds the variance over all three
// colors after the single absolute image registration for the field.
struct SColor {double E,d,W;};
KERNEL void sMono(const Lens*L,const SlopePoint*src,SColor*mono,Env*E){
    int b=blockIdx.x,k=threadIdx.x;
    if(k>=24)return;
    int g=k/3,w=k%3,axis=g&1,j=(g/2)*3+w;
    const SlopePoint*r=src+b*192+j*16;
    double width=axis?2.*r[3].hit.u:r[1].hit.v-r[2].hit.v;
    double e=0.,eh=0.,rim=0.,wt=0.,edge=0.;
    for(int i=1;i<16;i++){
        double s=exp(2.*r[i].hit.logA),u=sAxis(r[i].Z,axis);
        if(i<6){
            double x,y;sLocate(i,x,y);
            double nu=axis?x:y,t=sRim(i);
            rim+=t*s*fabs(nu);wt+=t*fabs(nu);edge+=2.*t*s*u*nu;
        }else{
            e+=s*.1;eh+=s*.1*u*u;
        }
    }
    double delta=40.*wl0(w)/fabs(width);
    double lead=2.*delta/PI*rim/(wt*e);
    double next=.5*delta*delta*(eh-edge)/e;
    double d=lead+next;
    if(!(delta<.55&&e>1.e-16&&d>0.&&d<1.))atomicAdd(&E[b].bad,1);
    mono[b*24+k]={e,d,width};
}
KERNEL void sPoly(const Lens*L,const SlopePoint*src,const SColor*mono,double*out,Quality*Q,Env*E){
    int b=blockIdx.x,s=threadIdx.x/32,i=threadIdx.x&31;
    int axis=s&1,w=i/10,group=3*(s/2);
    const SColor*t=mono+b*24+3*s;
    const SlopePoint*r=src+b*192+16*group;
    double wt=0.,p=0.,a=0.,d=0.,power=0.;
    if(i<30){
        auto&v=r[16*w+6+i%10];auto&c=r[16*w];
        a=t[w].d;power=t[w].E;
        wt=exp(2.*v.hit.logA)/(30.*power);
        d=a/30.;
        double z=slopePhi(v,c,L[b].xp,axis,slopeMode==2);
        p=slopeMode==2?-40.*PI*z:80.*PI*z/t[w].W;
        if(!axis)p-=40.*PI*(c.hit.y-r[16].hit.y);
        if(!(isfinite(p+wt+d))){
            atomicAdd(&E[b].bad,1);
            wt=0.;p=0.;d=0.;
        }
    }
    double loss=sumwarp(d),av=sumwarp(wt*p);
    av=axis?0.:__shfl_sync(0xffffffffu,av,0);
    loss=__shfl_sync(0xffffffffu,loss,0);
    double h=p-av,v=sumwarp(.5*wt*h*h);
    v=__shfl_sync(0xffffffffu,v,0);
    double c=slopeMode?.05:loss+.5*v;
    double*z=out+b*NR+s*31;
    if(i<30)z[i+1]=sqrt(fmax(0.,wt*c*.125))*h;
    if(i==0){
        z[0]=.3535533905932737622*loss;
        Q[b].m[s]=1.-sqrt(sq(loss)+2.*v*c);
    }
}
KERNEL void sEnd(const SColor*T,const double*res,Quality*Q){
    int b=blockIdx.x;
    double e=1.,a=0.;
    for(int i=0;i<24;i++)e=fmin(e,T[b*24+i].E);
    for(int j=0;j<NR;j++)a+=sq(res[b*NR+j]);
    if(!isfinite(a))Q[b].bad=1.;
    Q[b].v=a;Q[b].flux=e;Q[b].aligned=0.;
}

KERNEL void sCal(const Lens*Ls,const SlopePoint*src,double*diag,int*bad){
    int b=blockIdx.x,i=threadIdx.x;
    if(i>=192||i%16<6)return;
    int g=i/16,w=g%3;
    const auto&L=Ls[b];
    const auto&r=src[b*192+i];
    const auto&c=src[b*192+16*g];
    double a=(g/3)*10.,x,y;sLocate(i%16,x,y);
    double R=sqrt(sq(L.xp)+sq(c.hit.y)),eps=1.e-4;
    Ref q={c.hit.y,c.hit.s,R,1.,1.,2.*PI};
    for(int t=0;t<2;t++){
        Hit m,p;
        double dx=t?eps:0.,dy=t?0.:eps,walk;
        int n=0;
        bool ok=shoot(L,w,a,x-dx,y-dy,m,nullptr,walk,n)&&shoot(L,w,a,x+dx,y+dy,p,nullptr,walk,n);
        if(!ok){atomicAdd(bad+b,1);continue;}
        double z[]={sAxis(r.U,t),sAxis(r.V,t),sAxis(r.X,t),sAxis(r.Y,t),sAxis(r.Z,t),slopePhi(r,c,L.xp,t)};
        double d[]={p.u-m.u,p.v-m.v,p.x-m.x,p.y-m.y,p.logA-m.logA,phase(p,q)-phase(m,q)};
        for(int k=0;k<6;k++){
            if(!isfinite(d[k]+z[k]))atomicAdd(bad+b,1);
            maxpos(diag+12*b+k,fabs(d[k]/(2.*eps)-z[k]));
            maxpos(diag+12*b+k+6,fabs(z[k]));
        }
    }
}

