// Three-wavelength transfer on a fixed d-line leaf.  X,Y are divided by
// their initial values.  No approximation of the refractive indices.
// The complete local least squares subproblem in one coordinate has a
// quartic derivative after positive denominators are removed.
template<int N> __device__ inline double value6p(const double *p,double x){
  double v=p[N];for(int j=N-1;j>=0;j--)v=v*x+p[j];return v;
}
// Root proposals from monotonic intervals. Handle numerically zero leading
// coefficients and include stationary zeros. No root-count certificate.
template<int N> __device__ inline int zeros6p(const double*p,double lo,double hi,double *r){
  if(!(lo>0.&&hi>lo))return 0;
  if constexpr(N==1){
    if(p[1]==0.)return 0;
    double t=-p[0]/p[1];if(t<lo||t>hi)return 0;
    r[0]=t;return 1;
  }else{
    double d[N],mid[N-1],scale=0.;
    for(int j=N;j>=0;j--)scale=scale*fmax(1.,hi)+fabs(p[j]);
    if(!(scale>1.e-38))return 0;
    if(p[N]==0.)return zeros6p<N-1>(p,lo,hi,r);
    for(int i=0;i<N;i++)d[i]=(i+1)*p[i+1];
    int n=zeros6p<N-1>(d,lo,hi,mid),nr=0;
    double a=lo,fa=value6p<N>(p,a);
    for(int j=0;j<=n&&nr<N;j++){
      double b=j<n?mid[j]:hi,fb=value6p<N>(p,b);
      if(fa*fb<0.){
        double x=a,y=b,q=fa;
        for(int k=0;k<47;k++){
          double s=.5*(x+y),z=value6p<N>(p,s);
          if(q*z<=0.)y=s;else{x=s;q=z;}
        }
        r[nr++]=.5*(x+y);
      }else if(fabs(fb)<1.e-14*scale&&(nr==0||fabs(r[nr-1]-b)>1.e-10))r[nr++]=b;
      a=b;fa=fb;
    }
    return nr;
  }
}
struct Disp6 {
  double a,b,h,P,E,B;
  __device__ void init(double p,double u,double n,double N){
    double gam=(N-1.)/(n-1.),sig=n/N,g=gam*sig;
    B=1.+g*(u-1.);P=gam*B*p/u;
    E=-gam*(1.-g)*sq6((u-1.)/u);
    a=1.-g*(1.-1./u)+E;b=P-g*p;h=sig*u-B;
  }
};
struct Leaf6{
  double p,q,b,u,h,X,Y,Z,n,m,xmin,ymin;
  __device__ bool init(const double*s,const double*g,const double*target){
    double N=g[1],M=g[4],e=s[4]/N,k=s[6]/M;
    p=(N-1.)*(s[0]-s[1]+e*(N-1.)*s[0]*s[1]);
    q=(M-1.)*(s[2]-s[3]+k*(M-1.)*s[2]*s[3]);
    b=1.+e*(N-1.)*s[1];u=1.-k*(M-1.)*s[2];
    if(!(b>.015&&u>.015))return false;
    X=e/b;Y=k/u;h=s[5]+X+Y;Z=s[7];n=target[1];m=target[4];
    xmin=2.00001/(b*n*X);ymin=2.00001/(u*m*Y);
    return X>0.&&Y>0.&&X*xmin+Y*ymin<h;
  }
  __device__ bool restore(double x,double y,double *s)const{
    double e=X*x*b,k=Y*y*u,ag=h-X*x-Y*y;
    if(!(x>=xmin&&y>=ymin&&ag>1.e-7))return false;
    s[0]=(1.-(1.-e*p)/b)/((n-1.)*e);
    s[1]=(b-1.)/((n-1.)*e);
    s[2]=(1.-u)/((m-1.)*k);
    s[3]=((1.-k*q)/u-1.)/((m-1.)*k);
    s[4]=e*n;s[5]=ag;s[6]=k*m;s[7]=Z;
    return s[0]>0.&&fabs(s[0])+fabs(s[1])+fabs(s[2])+fabs(s[3])<.78;
  }
};
struct Spectra6{
  // coefficients at powers (-1,0,1) x (-1,0,1), then homogeneous offset
  double coeff[5][3][3];
  __device__ void assemble(const Leaf6&L,const double*g,const double*ref,const double*rg){
    for(int a=0;a<5;a++)for(int i=0;i<3;i++)for(int j=0;j<3;j++)coeff[a][i][j]=0.;
    for(int w=0;w<=2;w+=2){
      Disp6 l,r;l.init(L.p,L.b,L.n,g[w]);r.init(L.q,L.u,L.m,g[3+w]);
      double f0=-L.Z*r.E,f1=r.B-L.Z*r.P;
      double j0=L.h*f0,j1=L.h*f1+L.Z*r.a,j2=r.h+L.Z*r.b;
      auto A=coeff[w];auto B=coeff[w+1];
      A[0][0]=-j0*l.E;A[0][1]=-j1*l.E;A[0][2]=-j2*l.E;
      A[1][0]=f0*l.a-j0*l.P;A[1][1]=f1*l.a-j1*l.P;A[1][2]=-j2*l.P;
      A[2][0]=f0*l.b;A[2][1]=f1*l.b;
      B[1][0]=j0*l.B;B[1][1]=j1*l.B;B[1][2]=j2*l.B;
      B[2][0]=f0*l.h;B[2][1]=f1*l.h;
      for(int i=0;i<3;i++)for(int j=0;j<3;j++){
        double scale=(i==0?1./L.X:(i==1?1.:L.X))*(j==0?1./L.Y:(j==1?1.:L.Y));
        A[i][j]*=scale;B[i][j]*=scale;
      }
      Matrix6 M=train6(ref,rg[w],rg[w+3]);M.space(L.Z);
      A[1][1]-=M.a;B[1][1]-=M.b;
    }
    coeff[4][1][1]=1.;
  }
  __device__ void slice(int axis,double t,double abc[3][5])const{
    for(int k=0;k<3;k++)for(int i=0;i<5;i++){
      const auto c=coeff[i];
      abc[k][i]=axis?c[0][k]/t+c[1][k]+c[2][k]*t:c[k][0]/t+c[k][1]+c[k][2]*t;
    }
  }
  __device__ int resultants(const Leaf6&L,double *xr,double*yr)const{
    double A[3],B[3],C[3],D[3],E[3],P[6]={};
    for(int i=0;i<3;i++){
      A[i]=coeff[0][0][i]-coeff[2][0][i];B[i]=coeff[0][1][i]-coeff[2][1][i];
      C[i]=coeff[0][2][i]-coeff[2][2][i];D[i]=coeff[1][1][i]-coeff[3][1][i];
      E[i]=coeff[1][2][i]-coeff[3][2][i];
    }
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)for(int k=0;k<3;k++)
      if(i+j+k<=5)P[i+j+k]+=A[i]*E[j]*E[k]-B[i]*D[j]*E[k]+C[i]*D[j]*D[k];
    double roots[5];
    int n=zeros6p<5>(P,L.ymin,(L.h-L.X*L.xmin-1.e-5)/L.Y,roots),k=0;
    for(int i=0;i<n;i++){
      double y=roots[i],d=value6p<2>(D,y),e=value6p<2>(E,y);
      if(fabs(e)<1.e-16)continue;
      double x=-d/e;
      double r=value6p<2>(A,y)+x*(value6p<2>(B,y)+x*value6p<2>(C,y));
      if(fabs(r)<1.e-9*x*y&&x>=L.xmin&&L.X*x+L.Y*y<L.h){
        xr[k]=x;yr[k++]=y;
      }
    }
    return k;
  }
};
struct Inner6{
  double M[5][5];
  __device__ double metric(const double*a,const double*b)const{
    double v=0.;
    for(int i=0;i<5;i++)for(int j=0;j<5;j++)v+=M[i][j]*a[i]*b[j];
    return v;
  }
  __device__ void simple(){
    for(int i=0;i<5;i++)for(int j=0;j<5;j++)
      M[i][j]=(i==j&&i<4)?(i&1?.001142:.25*6.25*6.25):0.;
  }
  // Jacobian columns of the paraxial sensor row in the finite pupil.
  // y means are subtracted jointly, one shared focus slope is eliminated.
  __device__ bool aperture(const double*s,const double*g,int &calls){
    double T[6][6]={},h[4]={},walk=1.e50,cl=1.;
    for(int f=0;f<3;f++){
      double a=f*.02617993877991494365,chief=tan(a);
      double mean[6]={},block[6][6]={};
      for(int w=0;w<3;w++)for(int i=0;i<4;i++){
        double rho=6.25*sqrt(.5*(i&1?.78867513459481288225:.21132486540518711775));
        double x=rho,y=i<2?rho:-rho,v[2],t[2],J[6][2]={};
        ++calls;
        if(!fixed6(s,g,10,w,a,x,y,t,v,h,walk,cl))return false;
        if(w!=1){J[w][0]=x;J[w][1]=y;J[w+1][1]=chief;}
        J[4][0]=v[0];J[4][1]=v[1]-s[7]*chief;J[5][0]=t[0];J[5][1]=t[1];
        for(int j=0;j<6;j++){
          mean[j]+=J[j][1]/12.;
          for(int k=0;k<=j;k++)block[j][k]+=(J[j][0]*J[k][0]+J[j][1]*J[k][1])/12.;
        }
      }
      for(int j=0;j<6;j++)for(int k=0;k<=j;k++)T[j][k]+=block[j][k]-mean[j]*mean[k];
    }
    if(!(T[5][5]>1.e-12))return false;
    for(int j=0;j<5;j++)for(int k=0;k<=j;k++)
      M[j][k]=M[k][j]=T[j][k]-T[5][j]*T[5][k]/T[5][5];
    return true;
  }
  __device__ double solve(const Spectra6&U,int axis,double other,double lo,double hi)const{
    if(!(0.<lo&&lo<hi))return lo;
    double R[3][5];U.slice(axis,other,R);
    double *a=R[0],*b=R[1],*c=R[2];
    double P[5]={-metric(a,a),-metric(a,b),0.,metric(b,c),metric(c,c)};
    double roots[6];
    int n=zeros6p<4>(P,lo,hi,roots);
    roots[n++]=lo;roots[n++]=hi;
    double best=1.e90,result=lo;
    for(int i=0;i<n;i++){
      double v=roots[i],r[5];for(int k=0;k<5;k++)r[k]=a[k]/v+b[k]+v*c[k];
      double score=metric(r,r);if(score<best){best=score;result=v;}
    }
    return result;
  }
};

__device__ inline double abc6err(Matrix6 a,Matrix6 b){
 return fmax(fmax(fabs(a.a-b.a),fabs(a.d-b.d)),fmax(.01*fabs(a.b-b.b),100.*fabs(a.c-b.c)));
}
// Catalogue pool and initial states are shared. A trial is admitted only
// after a physical power reconstruction and independent finite ray sample.
extern "C" __global__ void generate6L(int B,int L,int arms,const double*arch,const double*old,
       double*X,const double*G,int*S,double*ab,double*report,int*counts){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=B)return;
 const int a=(i/L)%arms,b=i/(L*arms);
 const double *s=arch+16*b,*g=old+6*b,*v=G+6*i;
 double *z=X+9*i,*row=report+12*i;
 int *acc=counts+7*(i/L);
 for(int j=0;j<12;j++)row[j]=0.;
 S[i]=10;ab[i]=-2.;
 double guard=0.;
 for(int j=0;j<3;j++){z[j]=100.*s[j];z[j+3]=.1*s[4+j];}
 exchange6(s,g,v,0.,0.,1.,1.,z,guard);
 z[6]=0.;z[7]=.5;z[8]=.99999998;
 Leaf6 K;Spectra6 spec;Inner6 M;
 double st[8];
 if(!K.init(s,g,v)||!K.restore(1.,1.,st))return;
 atomicAdd(acc,1);
 if(a==3){
   int calls=0;bool success=M.aperture(st,v,calls);
   atomicAdd(acc+1,calls);if(!success)return;
   spec.assemble(K,v,st,v);
 }else{
   M.simple();spec.assemble(K,v,s,g);
 }
 double rxy[5],ry[5];
 int trials=1;
 if(a==1){
   trials=spec.resultants(K,rxy,ry);
   atomicAdd(acc+2,trials);atomicAdd(acc+3,1);
 }else if(a>1)trials=5;
 double best=1.e90;
 int nvalid=0,chosen=-1;
 Matrix6 T=train6(s,g[1],g[4]);
 const double f=-1./T.c;
 // The last proposal is a transparent fallback at the power-preserved shape.
 for(int j=-1;j<trials;j++){
   if(a==0&&j>=0)break;
   double x=1.,y=1.;
   if(j>=0&&a==1){x=rxy[j];y=ry[j];}
   if(j>=0&&a>1){
     double span=K.h-.00001;
     if(j){
       double cx=j<3?.915:.665,cy=j%2?.975:.655;
       x=fmax(K.xmin,cx);y=fmax(K.ymin,cy);
     }
     for(int k=0;k<10;k++){
       if((k+j)%2==0)x=M.solve(spec,0,y,K.xmin,(span-K.Y*y)/K.X);
       else y=M.solve(spec,1,x,K.ymin,(span-K.X*x)/K.Y);
     }
     atomicAdd(acc+4,10);
   }
   double t[8];if(!K.restore(x,y,t))continue;
   Matrix6 mt=train6(t,v[1],v[4]);
   double err=abc6err(mt,T);
   if(!(err<2.e-11))continue;
   double zz[9]={100.*t[0],100.*t[1],100.*t[2],.1*t[4],.1*t[5],.1*t[6],
                 10.*(K.Z-mt.a*f),.5,f-100.};
   double loss=0.,pen=0.,res[60];int work=0;
   bool ok=small_atlas(zz,v,10,res,loss,pen,work);
   atomicAdd(acc+5,work);
   if(!ok)continue;
   double ABC[3][5],q[5];
   spec.slice(0,y,ABC);
   for(int k=0;k<5;k++)q[k]=ABC[0][k]/x+ABC[1][k]+ABC[2][k]*x;
   double dr=0.;
   for(int k=0;k<=2;k+=2){
     Matrix6 u=train6(t,v[k],v[k+3]),o=a==3?train6(st,v[k],v[k+3]):train6(s,g[k],g[k+3]);
     u.space(K.Z);o.space(K.Z);
     dr=fmax(dr,fmax(fabs(u.a-o.a-q[k]),fabs(u.b-o.b-q[k+1])));
   }
   if(!(dr<=3.e-10))continue;
   if(j>=0)nvalid++;
   double key=loss+100.*pen;
   if(key<best){
     best=key;ab[i]=err;chosen=j;
     for(int p=0;p<9;p++)z[p]=zz[p];z[8]=fmin(.99999998,z[8]);
     row[0]=x;row[1]=y;row[2]=loss;row[3]=pen;row[4]=err;row[5]=dr;
     row[6]=M.metric(q,q);row[7]=q[0]-q[2];row[8]=q[1]-q[3];
   }
 }
 if(chosen>=0)atomicAdd(acc+6,1);
 if(!(best<1.e85)){
   // Reset to the same direct seed in every arm on a failed real replay.
   double err=0.;
   if(exchange6(s,g,v,0.,0.,1.,1.,z,err))ab[i]=-3.;
   z[8]=.99999998;z[7]=.5;
 }
 row[9]=chosen;row[10]=nvalid;row[11]=best;
}
