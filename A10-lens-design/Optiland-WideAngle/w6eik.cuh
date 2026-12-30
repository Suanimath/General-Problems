// Exact eikonal difference on two aimed rays in a fixed system.
// Beam A minus B.  All lengths including OPD below are in mm.
struct WEik {
    XState a,b;
    double op[2],tau[2],len[8],dl[8],path,cap,oplerr,logerr;
    int iterations;
};
struct WRefPair {
    WEik chief;double xp;
};
DEV double weSq(XVec p){return p.dot(p);}
__device__ __noinline__ bool weBeam(const XLens& s,const Lens& opt,int w,int v,
                   double theta,double x,double y,WEik&r){
    r=WEik{};
    const XVec k={0.,sin(theta),cos(theta)};
    XState l,h;
    if(!xAim(s,w,k,x*s.rad,y*s.rad,l,r.iterations)||!xAim(s,v,k,x*s.rad,y*s.rad,h,r.iterations))return false;
    r.op[0]=k.dot(l.x);r.op[1]=k.dot(h.x);
    double m=1.,n=1.,a=0.,b=0.;
    for(int j=0;j<=s.count;j++){
        XStep A,B;int idx=j==0?-1:s.im[j-1];
        double c=j==s.count?0.:s.c[j],t=j==s.count?0.:s.g[j];
        double p=j==s.count?1.:s.index(j,w),q=j==s.count?1.:s.index(j,v);
        XVec du=l.p*(1./m)-h.p*(1./n);
        if(!xStep(l,c,p,t,A,j>0)||!xStep(h,c,q,t,B,j>0))return false;
        double la=A.t*m,lb=B.t*n;
        r.op[0]+=m*la;r.op[1]+=n*lb;
        // The mixed term is n_bar * delta L - L_bar * delta n.
        r.path+=.25*weSq(du)*(n*la-m*lb);
        r.cap+=.25*c*(A.b-B.b)*weSq(l.x-h.x);
        if(idx>=0){
            double u=opt.al[3*idx+w],v1=opt.al[3*idx+v];
            r.tau[0]+=la*u;r.tau[1]+=lb*v1;
            r.len[idx]=.5*(la+lb);r.dl[idx]=la-lb;
            a+=(m-n)*r.len[idx];b+=(u-v1)*r.len[idx]+.5*(u+v1)*r.dl[idx];
        }
        m=p;n=q;
    }
    r.a=l;r.b=h;
    r.oplerr=fabs(r.op[0]-r.op[1]-a-r.path-r.cap-.5*(l.p+h.p).dot(l.x-h.x));
    r.logerr=fabs(r.tau[0]-r.tau[1]-b);
    return isfinite(r.oplerr+r.logerr);
}
DEV int wA(int i){return i==2?1:0;}
DEV int wB(int i){return i==1?1:2;}
KERNEL void weInit(const Lens*opt,XLens*s,WRefPair*R,int*bad){
    int i=threadIdx.x;
    if(i>=12)return;
    const Lens&l=opt[0];XLens a;
    double P=1.,Q=0.,T=0.,U=1.,n=1.,X=0.,Z=1.;
    a.stop=5;a.count=15;a.rad=l.a[32];
    for(int j=0;j<24;j++)a.n[j]=l.n[j];
    for(int p=0;p<15;p++){
        if(p==a.stop){a.A=P;a.B=Q;}
        int j=p<5?p:p+1;
        a.c[p]=l.a[j];a.g[p]=l.a[16+j];a.im[p]=j%2?-1:j/2;
        double m=a.index(p,1),f=(m-n)*a.c[p],d=a.g[p]/m;
        T-=f*P;U-=f*Q;P+=T*d;Q+=U*d;
        if(p>=a.stop){Z-=f*X;X+=Z*d;}
        n=m;
    }
    if(!i)*s=a;
    R[i].xp=-X/Z;
    if(!weBeam(a,l,wA(i%3),wB(i%3),(i/3)*PI/18.,0.,0.,R[i].chief))atomicAdd(bad,1);
}
DEV double weTail(XState s,XState c,double xp){
    double radius=hypot(xp,c.x.y);
    XVec d=s.x-c.x;
    double h=d.dot(s.p),q=(weSq(d)-h*h)/radius;
    return q/(1.+sqrt(1.-q/radius));
}
constexpr int WEC=54;
KERNEL void weTerms(const Lens*opt,const XLens*s,const WRefPair*ref,
                       const double*xy,int start,int count,int nodes,double*rows,int*bad){
   int j=blockIdx.x*blockDim.x+threadIdx.x;
   if(j>=count)return;
   j+=start;
   const int k=j/nodes,tag=k%3,u=wA(tag),v=wB(tag);
   double x=xy[3*(j%nodes)],y=xy[3*(j%nodes)+1],t=(k/3)*PI/18.;
   WEik z;const WEik&c=ref[k].chief;
   const Lens&l=opt[0];
   double*r=rows+j*WEC;
   if(!weBeam(*s,l,u,v,t,x,y,z)){atomicAdd(bad,1);return;}
   for(int i=0;i<WEC;i++)r[i]=0.;
   double xp=ref[k].xp;
   double a=weTail(z.a,c.a,xp),b=weTail(z.b,c.b,xp);
   XVec p=z.a.x-c.a.x,q=z.b.x-c.b.x;
   double wa=z.op[0]-c.op[0]-p.dot(z.a.p)+a,wb=z.op[1]-c.op[1]-q.dot(z.b.p)+b;
   r[0]=wa-wb;
   r[1]=z.path-c.path;
   r[2]=z.cap-c.cap;
   r[3]=.5*((z.a.p-c.a.p)+(z.b.p-c.b.p)).dot(c.a.x-c.b.x);
   r[4]=-.5*(p+q).dot(z.a.p-z.b.p);
   r[5]=a-b;
   double val=r[1]+r[2]+r[3]+r[4]+r[5];
   r[6]=-.5*(z.tau[0]-c.tau[0]); r[7]=-.5*(z.tau[1]-c.tau[1]);
   r[8]=z.oplerr;r[9]=z.logerr;r[10]=z.iterations;r[11]=wa;r[12]=wb;
   for(int i=0;i<8;i++){
       double h=z.len[i]-c.len[i],d=z.dl[i]-c.dl[i];
       val+=(r[13+i]=h*(l.n[3*i+u]-l.n[3*i+v]));
       r[21+i]=h*(l.n[3*i+1]-1.);
       r[29+i]=-.5*(h+.5*d)*l.al[3*i+u];
       r[37+i]=-.5*(h-.5*d)*l.al[3*i+v];
       r[45+i]=d;
   }
   r[53]=r[0]-val;
   if(!(isfinite(wa+wb+val)&&fabs(r[53])<3.e-10))atomicAdd(bad,1);
}
