// Dense, discrete OTF including integer lag interpolation, pupil-energy
// normalization, colour registration and directional output NA. Used to
// correct the merit gradient of w6eval. Only the differential of the
// pupil is interpolated, never the central value of its autocorrelation.
constexpr int IC=2*RN+AN;
// double2 has 16-byte alignment. Make the otherwise implicit pad explicit.
struct Totals { double e,pad; double2 z[4]; };
struct Back {double e,x[2],y[2],sgn[2],mix[2],reg,energy,dY,dXw,dYw;};
struct Objective {double v,m[8];};
static_assert(sizeof(Totals)==10*sizeof(double),"autocorrelation stride");
static_assert(sizeof(Back)==14*sizeof(double),"adjoint stride");
static_assert(sizeof(Objective)==9*sizeof(double),"objective stride");
DEV double width6(const Ref&r,int j){return j?r.wx:r.wy;}
DEV double lag6(const Ref&r,int j,int n){return 20.*r.wl*(n-1.)/fabs(width6(r,j));}
DEV double shift6(const Ref*refs,int b){return -40.*PI*(refs[b].Y-refs[b-b%3+1].Y);}
DEV double2 pupilRead(const double2*A,int n,int x,int y){
  if(x<0||x>=n||y<0||y>=n)return make_double2(0.,0.);
  return A[y*(n>>1)+(x>=n/2?x-n/2:n/2-1-x)];
}
// A separable cardinal table for the differential pullback. Half pupil,
// plus horizontal reflection. The full n by n correlation is evaluated.
KERNEL void basis6(int n,double*P){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n*n/2)return;
  int x=i%(n/2)+n/2,y=i/(n/2);
  double u=2.*x/(n-1.)-1.,v=2.*y/(n-1.)-1.,s=sqrt(u*u+v*v);
  double*p=P+IC*i;
  if(s>1.){for(int k=0;k<IC;k++)p[k]=0.;return;}
  double h=(1.+sqrt(1.-beta*beta))*s/(1.+sqrt(1.-beta*beta*s*s)),q=v/s;
  double r[2*RN],a[AN];
  for(int k=0;k<2*RN;k++)r[k]=ch(k,2*RN);
  for(int k=0;k<AN;k++)a[k]=ch(k,AN);
  for(int k=0;k<2*RN;k++)p[k]=lagrange<2*RN>(h,k,r);
  for(int k=0;k<AN;k++)p[k+2*RN]=lagrange<AN>(q,k,a);
}
KERNEL void pupil6(const Lens*s,const Ref*r,int n,double2*A,int*invalid){
  int b=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n*n/2)return;
  int x=i%(n/2)+n/2,y=i/(n/2);
  double u=2.*x/(n-1.)-1.,v=2.*y/(n-1.)-1.;
  double2 a={};
  if(u*u+v*v<=1.){
    Hit h={};double walk=0.;int it=0;
    bool ok=shoot(*s,b%3,(b/3)*10.,u,v,h,nullptr,walk,it);
    if(ok){a=make_double2(exp(h.logA),phase(h,r[b]));ok=walk>0.&&isfinite(a.x+a.y);}
    if(!ok){a=make_double2(0.,0.);atomicAdd(invalid,1);}
  }
  A[b*(n*n/2)+i]=a;
}
KERNEL void autocorr6(const Ref*r,int n,const double2*all,Totals*out,int*invalid){
  int b=blockIdx.y,y=blockIdx.x,x=threadIdx.x;
  const auto *A=all+b*(n*n/2);
  const double2 a=pupilRead(A,n,x,y);
  Totals&z=out[b*n+y];
  double e=sumblock(a.x*a.x);
  if(!x)z.e=e;
  for(int j=0;j<2;j++){
    double l=lag6(r[b],j,n);
    if(!(l>=0.&&l<n-1.)){if(!x)atomicAdd(invalid,1);l=0.;}
    double shift=j?0.:shift6(r,b),sign=width6(r[b],j)<0.?1.:-1.;
    for(int h=0;h<2;h++){
      int k=int(l)+h;
      auto p=pupilRead(A,n,x+j*k,y+(1-j)*k);
      double c,s;
      sincos(sign*(a.y-p.y)+shift,&s,&c);
      double re=sumblock(c*a.x*p.x);
      double im=sumblock(s*a.x*p.x);
      if(!x)z.z[2*j+h]=make_double2(re,im);
    }
  }
}
KERNEL void sum6(const Totals*x,int n,Totals*out){
  int b=blockIdx.x,t=threadIdx.x;
  const auto&r=x[b*n+t];
  double v=sumblock(r.e);
  if(!t)out[b].e=v;
  for(int j=0;j<4;j++){
    double a=sumblock(r.z[j].x),c=sumblock(r.z[j].y);
    if(!t)out[b].z[j]=make_double2(a,c);
  }
}
KERNEL void back6(const Totals*T,const Ref*r,int n,Back*adj,Objective*F,int*invalid){
  // One thread. q=(1-|Z|)^2/8; d q=(|Z|-1)/(12|Z|) Re(conj Z sum_c dm_c).
  for(int b=0;b<12;b++){
    Back a={};a.e=T[b].e;
    if(!(a.e>1.e-22)){++*invalid;a.e=1.;}
    a.reg=shift6(r,b);adj[b]=a;
  }
  double score=0.;
  for(int f=0;f<4;f++)for(int j=0;j<2;j++){
    double re=0.,im=0.,x[3],y[3],de[3],di[3];
    for(int w=0;w<3;w++){
      int b=3*f+w;
      Back&u=adj[b];
      double lag=lag6(r[b],j,n),q=lag-floor(lag);
      u.sgn[j]=width6(r[b],j)<0.?1.:-1.;
      u.mix[j]=q;
      const auto&a=T[b].z[2*j],&c=T[b].z[2*j+1];
      de[w]=(c.x-a.x)/u.e;di[w]=(c.y-a.y)/u.e;
      x[w]=a.x/u.e+q*de[w];y[w]=a.y/u.e+q*di[w];
      re+=x[w]/3.;im+=y[w]/3.;
    }
    double m=hypot(re,im);
    if(!(m>=0.&&m<=1.+1.e-10))++*invalid;
    F->m[2*f+j]=m;score+=.125*sq(1.-m);
    double scale=(m-1.)/(12.*fmax(m,1.e-20));
    for(int w=0;w<3;w++){
      int b=3*f+w;
      Back&u=adj[b];
      u.x[j]=scale*re/u.e;
      u.y[j]=scale*im/u.e;
      u.energy-=2.*scale*(re*x[w]+im*y[w])/u.e;
      double dw=-lag6(r[b],j,n)/width6(r[b],j)*scale*(re*de[w]+im*di[w]);
      if(j)u.dXw=dw;
      else{
        u.dYw=dw;
        double dy=-40.*PI*scale*(-re*y[w]+im*x[w]);
        u.dY+=dy;adj[3*f+1].dY-=dy;
      }
    }
  }
  F->v=score;
}
KERNEL void pixel6(const Back*adj,int n,const Ref*r,const double2*all,double2*grad){
  int b=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n*n/2)return;
  int x=i%(n/2)+n/2,y=i/(n/2);
  auto *A=all+b*(n*n/2);double2 a=A[i];
  const auto&u=adj[b];
  double dlog=u.energy*a.x*a.x,dp=0.;
  if(a.x>0.)for(int j=0;j<2;j++){
    double reg=j?0.:u.reg;
    int lo=int(lag6(r[b],j,n));
    for(int h=0;h<2;h++)for(int lr=-1;lr<=1;lr+=2){
       int k=lr*(lo+h);
       double2 p=pupilRead(A,n,x+j*k,y+(1-j)*k);
       double w=a.x*p.x*(h?u.mix[j]:1.-u.mix[j]);
       double sign=lr*u.sgn[j],c,s;
       sincos(sign*(a.y-p.y)+reg,&s,&c);
       dlog+=w*(u.x[j]*c+u.y[j]*s);
       dp+=sign*w*(-u.x[j]*s+u.y[j]*c);
    }
  }
  // The reflected pixel has the same differential in a centred lens.
  grad[b*(n*n/2)+i]=make_double2(2.*dlog,2.*dp);
}
KERNEL void project6(const double*P,int n,const double2*grad,double2*nodal){
  int b=blockIdx.y,j=blockIdx.x,t=threadIdx.x;
  double u=0.,v=0.;
  for(int i=t;i<n*n/2;i+=blockDim.x){
     const double*q=P+IC*i;
     double a=q[j/AN]*q[2*RN+j%AN]+q[2*RN-1-j/AN]*q[2*RN+AN-1-j%AN];
     double2 h=grad[(n*n/2)*b+i];
     u=fma(a,h.x,u);v=fma(a,h.y,v);
  }
  double x=sumblock(u),y=sumblock(v);
  if(!t)nodal[b*NP+j]=make_double2(x,y);
}
KERNEL void contract6(const double2*waves,const Ref*ref,const double2*g,const Back*adj,
                     double*jac){
  int k=blockIdx.x,t=threadIdx.x;
  int p=1+2*k,m=p+1;
  double d=0.;
  for(int i=t;i<12*NP;i+=blockDim.x){
    const auto&a=waves[p*(12*NP)+i],&b=waves[m*(12*NP)+i];
    d+=g[i].x*(a.x-b.x)+g[i].y*(a.y-b.y);
  }
  if(t<12){
    const auto&a=ref[p*12+t],&b=ref[m*12+t];
    const auto&u=adj[t];
    d+=u.dY*(a.Y-b.Y)+u.dXw*(a.wx-b.wx)+u.dYw*(a.wy-b.wy);
  }
  double v=sumblock(d);
  if(!t)jac[k]=v/(2.*hfd);
}


KERNEL void pixelMove(const Lens*s,const double*step,int sign,Lens*out){
  double z[NZ];encode(*s,z);*out=*s;
  for(int j=0;j<NZ;j++)z[j]+=sign*step[j];
  chart(*out,z);
}
KERNEL void pixelDirection(int i,double h,double*z){
  int j=threadIdx.x;
  if(j<NZ)z[j]=i>=0?(i==j?h:0.):h*sin((3.04159-i)*(j+1)*1.417);
}
KERNEL void pixelCheck(const double*dx,const double*jac,const Objective*hi,
                       const Objective*lo,double*out){
  double p=dot29(dx,jac),f=.5*(hi->v-lo->v);
  out[0]=hi->v;out[1]=lo->v;out[2]=f;out[3]=p;out[4]=f-p;
  out[5]=fabs(f-p)/fmax(1.e-19,fmax(fabs(f),fabs(p)));
}
KERNEL void setGradient(const Lens*s,const Quality*q,const Objective*T,const double*jac,int n,
        double weight,double*H,const int*bad,int*fail,double*correction,double*stats,
        Lens*best,Quality*bestq,double*record){
  int j=threadIdx.x;
  if(j<NZ){
    double grad=n==1?jac[j]:weight*jac[j]+(1.-weight)*jac[NZ+j];
    double finite=(q[1+2*j].v-q[2+2*j].v)/(2.*hfd);
    correction[j]=grad-finite;
    stats[j]=-2.*H[NZ*NZ+j];stats[NZ+j]=grad;
    stats[2*NZ+j]=finite;
    H[NZ*NZ+j]=-.5*grad;
  }
  if(!j){
    Quality u=*q;
    u.v=n==1?T[0].v:weight*T[0].v+(1.-weight)*T[1].v;
    for(int k=0;k<8;k++)u.m[k]=T[0].m[k];
    for(int k=0;k<n;k++)if(bad[k]||!isfinite(T[k].v))fail[0]=1;
    for(int k=0;k<NS;k++)if(q[k].bad)fail[0]=1;
    record[0]=q[0].v;record[1]=u.v;record[2]=q[0].slack;record[3]=fail[0];
    record[4]=T[0].v;record[5]=n>1?T[1].v:0.;
    // Only a direct optical evaluation enters the archive; the
    // first-order-corrected trial merit is never eligible.
    record[6]=0.;
    if(!fail[0]&&feasible(u)&&u.v<bestq->v){
       *bestq=u;*best=*s;record[6]=1.;
    }
  }
}
KERNEL void tiltTrial(const Lens*origin,const Lens*test,const double*correction,Quality*q){
   int i=blockIdx.x;
   double u[NZ],v[NZ];
   encode(origin[0],u);encode(test[i],v);
   for(int j=0;j<NZ;j++)q[i].v+=correction[j]*(v[j]-u[j]);
}

