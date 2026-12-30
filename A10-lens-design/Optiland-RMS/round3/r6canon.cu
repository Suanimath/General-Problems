// Three lenses per side. All powers multiplied by f; reduced lengths
// divided by f. The real aperture is at the back surface of E3.
struct RHalf {
 double p[6],g[5],nin[6];
 D FM walk(bool stripped=false)const{
    FM m;m.reset();
    for(int i=0;i<6;i++){
       if(!(stripped&&(i==0||i==5)))m.power(p[i]);
       if(i<5)m.space(g[i]);
    }
    return m;
 }
 D double petz()const{
    double v=0.;for(int i=0;i<6;i++)v+=p[i]/nin[i];return v;
 }
 D void take(const double*s,int j){
    for(int i=0;i<6;i++){
       nin[i]=s[25+3*((i+j)>>1)];
       p[i]=FREF*(nin[i]-1.)*s[j+i]*((i&1)?-1.:1.);
       if(i<5)g[i]=s[12+j+i]/(FREF*((i&1)?1.:nin[i]));
    }
 }
 D void put(double*s,int j)const{
    for(int i=0;i<6;i++){
       s[j+i]=p[i]*((i&1)?-1.:1.)/(FREF*(nin[i]-1.));
       if(i<5)s[j+i+12]=g[i]*FREF*((i&1)?1.:nin[i]);
    }
 }
};
D double rpMismatch(FM a,FM b){
 return fmax(fmax(fabs(a.a-b.a),fabs(a.b-b.b)),fmax(fabs(a.c-b.c),fabs(a.d-b.d)));
}
struct RPArc {
 FM goal;double petz;
 int a,b;
 double roots[2],e[4],d[4];
 __device__ __noinline__ int setup(RHalf&m,int choice){
    int left[]={1,1,1,2,2,3},right[]={2,3,4,3,4,4};
    a=left[choice];b=right[choice];
    if(!(fabs(goal.b)>1.e-9))return 0;
    m.p[0]=m.p[5]=0.;
    for(int i=0;i<4;i++){
        m.p[a]=i&1;m.p[b]=(i>>1)&1;
        FM u=m.walk();
        e[i]=u.b-goal.b;
        d[i]=(u.a-goal.a)/m.nin[0]+(u.d-goal.d)/m.nin[5]+goal.b*(m.petz()-petz);
    }
    e[3]+=e[0]-e[1]-e[2];d[3]+=d[0]-d[1]-d[2];
    e[2]-=e[0];d[2]-=d[0];e[1]-=e[0];d[1]-=d[0];
    double c=e[0]*d[2]-d[0]*e[2],q=e[3]*d[1]-d[3]*e[1];
    double h=e[0]*d[3]+e[1]*d[2]-d[0]*e[3]-d[1]*e[2];q=-q;
    double scale=fmax(fabs(c),fmax(fabs(q),fabs(h)));
    if(!(scale>1.e-24))return 0;
    q/=scale;c/=scale;h/=scale;
    if(fabs(q)<1.e-14){
       if(!(fabs(h)>1.e-14))return 0;roots[0]=-c/h;return 1;
    }
    double disc=fma(-4.*q,c,h*h);
    if(!(disc>=0.))return 0;
    double u=-.5*(h+copysign(sqrt(disc),h));roots[0]=u/q;
    if(disc==0.||u==0.)return 1;
    roots[1]=c/u;return 2;
 }
 D bool apply(RHalf&m,int i,double&err)const{
    double x=roots[i],e2=e[2]+e[3]*x,d2=d[2]+d[3]*x;
    m.p[a]=x;
    m.p[b]=fabs(e2)>fabs(d2)?-(e[0]+e[1]*x)/e2:-(d[0]+d[1]*x)/d2;
    FM M=m.walk(true);
    m.p[0]=(M.a-goal.a)/goal.b;
    m.p[5]=(M.d-goal.d)/goal.b;
    err=fmax(rpMismatch(m.walk(),goal),fabs(m.petz()-petz));
    for(int k=0;k<6;k++)if(!(fabs(m.p[k])<15.&&isfinite(m.p[k])))return false;
    return err<1.e-8;
 }
};
struct RPPair {
 RHalf L,R;
 RPArc F,G;
 double mg,shear,ent,transfer,gap,QA,QB;
 int nx,ny;
 D void build(const double*s,const double*z,int id,int band,unsigned seed,int varying,int relax){
    L.take(s,0);R.take(s,6);
    FM f=L.walk(),h=R.walk();
    double gl=s[17]/FREF;
    unsigned rng=seed+id*743129u;
    const double lo[]={0.,.002,.01,.035,.088,.18},hi[]={0.,.01,.035,.088,.18,.32};
    mg=id>0?1.+(id%2?1.:-1.)*(lo[band]+unitRF(rng+112u)*(hi[band]-lo[band])):1.;
    double step=id>0?(.001+.075*sqRF(unitRF(rng+1u))+.4*fabs(mg-1.)):0.;
    ent=varying?step*(2.*unitRF(rng+2u)-1.):0.;
    shear=step*2.*(2.*unitRF(rng+3u)-1.);
    transfer=step*.24*(2.*unitRF(rng+4u)-1.);
    gap=gl*exp(2.*step*(2.*unitRF(rng+5u)-1.));
    F.petz=L.petz()+transfer;G.petz=R.petz()-transfer;
    // F' = Q F T(e)
    QA=mg*f.a;QB=mg*(f.b+ent*f.a);
    F.goal={QA,QB,shear*f.a+f.c/mg,shear*(f.b+ent*f.a)+(f.d+ent*f.c)/mg};
    // H' = H T(g_old) Q^-1 T(-g_new)
    h.b+=gl*h.a;h.d+=gl*h.c;
    double a=h.a/mg-shear*h.b,c=h.c/mg-shear*h.d;
    G.goal={a,mg*h.b-gap*a,c,mg*h.d-gap*c};
    for(int i=0;i<6;i++){
       L.nin[i]=z[25+3*(i>>1)];R.nin[i]=z[34+3*(i>>1)];
       if(i&&i!=5){
          L.p[i]+=step*(2.*unitRF(rng+300u+i)-1.)*(.5+fabs(L.p[i]));
          R.p[i]+=step*(2.*unitRF(rng+400u+i)-1.)*(.5+fabs(R.p[i]));
       }
       if(i==5)continue;
       if(relax&&!(i&1)){
          L.g[i]*=s[25+3*(i>>1)]/L.nin[i];
          R.g[i]*=s[34+3*(i>>1)]/R.nin[i];
       }
       double u=unitRF(rng+500u+i),v=unitRF(rng+600u+i);
       L.g[i]*=exp(step*(2.*u-1.));R.g[i]*=exp(step*(2.*v-1.));
       if(i==1&&id>0&&id%4==2)R.g[i]+=step*.14*unitRF(rng+17u);
    }
    int key=id<0?(-id-1):int(rfMix(rng+684u)%36);
    nx=F.setup(L,key%6);ny=G.setup(R,key/6);
 }
 D bool apply(int root,double*s,double&err){
    double a,b;
    if(!(F.apply(L,root%2,a)&&G.apply(R,root/2,b)))return false;
    L.put(s,0);R.put(s,6);
    err=fmax(a,b);s[17]=gap*FREF;
    s[54]=QA*FREF/(2.*4.079999998);s[55]=QA;s[56]=QB*FREF;
    return true;
 }
};


__device__ __noinline__ bool rpAim(const double*f,double t,int w,double qx,double qy,Hit&h,int&calls){
  const double ax=qx*f[54],ay=qy*f[54];
  double x=ax/f[55],y=(ay-f[56]*tan(t))/f[55];
  V inc={0.,sin(t),cos(t)},p,a,b;
  for(int it=0;it<8;++it){
     calls++;if(!trace(f,5,inc,x,y,w,true,p,h))return false;
     double rx=ax-p.x,ry=ay-p.y;
     if(fabs(rx)+fabs(ry)<1.e-10){
        ++calls;
        return trace(f,5,inc,x,y,w,false,p,h)&&h.path>-.82;
     }
     const double e=4.e-6;
     calls++;if(!trace(f,5,inc,x+e,y,w,true,a,h))return false;
     calls++;if(!trace(f,5,inc,x,y+e,w,true,b,h))return false;
     a=a+p*(-1.);b=b+p*(-1.);
     double d=a.x*b.y-a.y*b.x;
     if(!(fabs(d)>1.e-18))return false;
     x+=e*(b.y*rx-b.x*ry)/d;y+=e*(a.x*ry-a.y*rx)/d;
  }
  return false;
}
__device__ __noinline__ bool rpImage(const double*f,double*q,int&count,int&tracecalls){
 double norm=0.,den=0.,num=0.,high=0.,split=0.,span=0.,dist=0.;
 #pragma unroll 1
 for(int field=0;field<3;field++){
    double theta=(field?(field==1?10.:14.):0.)*(PI/180.);
    double center=FREF*tan(theta),yy=0.,vv=0.,n=0.,d=0.,b=0.;
    double A[3];
    #pragma unroll 1
    for(int w=0;w<3;w++){
       double ax=0.,ay=0.,bx=0.,by=0.,y=0.,v=0.,zz=0.;
       constexpr double C[4]={.382683432365089772,.923879532511286756,.923879532511286756,.382683432365089772};
       constexpr double S[4]={.923879532511286756,.382683432365089772,-.382683432365089772,-.923879532511286756};
       int nr=field?8:2;
       #pragma unroll 1
       for(int i=0;i<nr;i++){
          double rad=sqrt(i%2?.7886751345948129:.2113248654051871);
          Hit h;count++;
          // On axis both orthogonal weighted moments are needed only at 14 deg.
          if(!rpAim(f,theta,w,field?C[i/2]*rad:rad,field?S[i/2]*rad:0.,h,tracecalls))return false;
          h.y-=center;
          zz+=sqRF(h.x)+sqRF(h.y);
          ax+=sqRF(h.sx);ay+=sqRF(h.sy);bx+=h.x*h.sx;by+=h.y*h.sy;
          y+=h.y;v+=h.sy;
       }
       y/=nr;v/=nr;
       yy+=y;vv+=v;n+=zz/nr;d+=(ax+ay)/nr;b+=(bx+by)/nr;
       if(field==2){
           ax/=nr;ay=ay/nr-v*v;bx/=nr;by=by/nr-y*v;
           if(!(ax>1.e-9&&ay>1.e-9))return false;
           high+=fmax(0.,zz/nr-y*y-bx*bx/ax-by*by/ay)/3.;
           A[w]=by/ay-bx/ax;
           split+=sqRF(A[w])*(ax*ay/(ax+ay))/3.;
       }
       if(w==1&&field)dist=fmax(dist,fabs(y)/center);
    }
    norm+=n-yy*yy/3.;den+=d-vv*vv/3.;num+=b-vv*yy/3.;
    if(field==2)span=A[0]-A[2];
 }
 if(!(den>1.e-6))return false;
 double shift=-num/den,m=1.e6*fmax(0.,norm+shift*num)/9.;
 q[0]=m;q[1]=shift;q[2]=1.e6*high;q[3]=1.e6*split;q[4]=span*1.e3;q[5]=dist;
 return fabs(shift)<4.&&m<4.e6&&isfinite(m+span+high+split+dist);
}
extern "C" __global__ void rpCheck(const double*s,double*diagnostic,int*bad){
 int j=threadIdx.x;if(j>=36)return;
 RPPair r;r.build(s,s,-1-j,0,11,0,0);
 double m=1.e50,y[60];
 for(int i=0;i<60;i++)y[i]=s[i];
 for(int i=0;i<r.nx;i++)for(int k=0;k<r.ny;k++){
    double e;
    if(!r.apply(2*k+i,y,e))continue;
    double v=e;
    for(int l=0;l<24;l++)v=fmax(v,fabs(y[l]-s[l]));
    m=fmin(v,m);
 }
 diagnostic[j]=m;
 if(!(m<1.e-4))atomicAdd(bad,1);
 if(!j){int rays=0,tracecalls=0;
   if(!rpImage(s,diagnostic+36,rays,tracecalls))atomicAdd(bad,1);
 }
}
extern "C" __global__ void rpScan(const double*s,const double*z,I band,I seed,I varying,I relax,
 I n,I off,double*cost,int*code,unsigned long long*cnt){
 int idx=off+threadIdx.x+blockDim.x*blockIdx.x;if(idx>=n)return;
 code[idx]=code[n+idx]=-1;cost[idx]=cost[n+idx]=1.e100;
 RPPair pair;pair.build(s,z,idx+1,band,seed,varying,relax);
 if(!(pair.nx&&pair.ny))return;
 atomicAdd(cnt,1ULL);atomicAdd(cnt+1,(unsigned long long)(pair.nx*pair.ny));
 double f[60];for(int j=0;j<60;++j)f[j]=s[j];
 for(int j=0;j<18;++j)f[24+j]=z[24+j];
 int traced=0,sub=0;
 #pragma unroll 1
 for(int u=0;u<pair.nx;u++)for(int v=0;v<pair.ny;v++){
    double err;
    if(!pair.apply(2*v+u,f,err))continue;
    atomicAdd(cnt+2,1ULL);
    double a=shapeRF(s,f,0),b=shapeRF(s,f,4),c=shapeRF(s,f,8);
    if(!(a>=0.&&b>=0.&&c>=0.))continue;
    atomicAdd(cnt+3,1ULL);
    double q[6];
    if(!rpImage(f,q,traced,sub))continue;
    atomicAdd(cnt+4,1ULL);
    double penalty=24.*(a+b+c)+sqRF(240.*fmax(q[5]-.0201,0.));
    double ordinary=q[0]+penalty;
    double focus=ordinary+.25*q[2]+.7*q[3]+.00008*sqRF(q[4]);
    if(ordinary<cost[idx]){cost[idx]=ordinary;code[idx]=2*v+u;}
    if(focus<cost[n+idx]){cost[n+idx]=focus;code[n+idx]=2*v+u;}
 }
 if(traced)atomicAdd(cnt+5,(unsigned long long)traced);
 if(sub)atomicAdd(cnt+6,(unsigned long long)sub);
 if(code[idx]>=0)atomicAdd(cnt+7,1ULL);
}
extern "C" __global__ void rpPack(const double*s,const double*z,I band,I seed,I varying,I relax,I arm,
 I maxk,const int*top,const int*code,double*out,double*info,int*bad){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=maxk)return;
 int idx=top[i];
 RPPair p;p.build(s,z,idx+1,band,seed,varying,relax);
 double f[60];for(int j=0;j<60;j++)f[j]=s[j];
 for(int j=0;j<18;j++)f[24+j]=z[24+j];
 double e,q[6];int a=0,b=0;
 if(!(p.apply(code[idx],f,e)&&rpImage(f,q,a,b))){atomicAdd(bad,1);return;}
 double*d=out+64*(2*i+arm);
 for(int j=0;j<64;j++)d[j]=z[j];
 for(int j=0;j<12;j++){
    double m=f[25+3*(j>>1)];d[j]=f[j]*100.*(m-1.)*((j&1)?-1.:1.);
    if(j!=11)d[12+j]=f[12+j]/((j&1)?1.:m);
 }
 d[23]+=q[1]/.05;
 d[48]=.0002;d[49]=0.;d[50]=16*i+band+1;d[51]=arm;
 d[52]=p.mg;d[53]=e;d[56]=0.;d[57]=0.;
 double*v=info+14*(2*i+arm);
 for(int j=0;j<6;j++)v[j]=q[j];
 v[6]=p.mg;v[7]=p.shear;v[8]=p.ent;v[9]=p.transfer;v[10]=p.gap;v[11]=e;v[12]=idx;v[13]=code[idx];
}

