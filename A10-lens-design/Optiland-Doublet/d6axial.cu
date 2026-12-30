// Wronskian charts. Includes both families of fixed-height inversion.
#define DHK extern "C" __global__
#define DHD __device__ __noinline__
constexpr int HD_LEDGER=14;
DHD void fillglassDH(OAAxis<4>&A,const double*g){
  for(int k=0;k<3;k++){
      A.medium[1][k]=g[k];A.medium[3][k]=g[k+3];
      A.medium[0][k]=A.medium[2][k]=A.medium[4][k]=1.;
  }
}
struct DHRef {
   double Z,P,axis,f;
   Matrix6 M,F,C;
   double height[4],red[3],goal[3];
   __device__ void make(const double*o,const double*g){
       M=train6(o,g[1],g[4]);F=train6(o,g[0],g[3]);C=train6(o,g[2],g[5]);
       Z=M.b/M.a;axis=o[7];f=-1./M.c;
       P=(1.-1./g[1])*(o[0]-o[1])+(1.-1./g[4])*(o[2]-o[3]);
       F.space(axis);C.space(axis);
       OAAxis<4>A;fillglassDH(A,g);
       A.in=0.;A.out=M.c;
       double h=1.,v=0.;
       for(int i=0;i<4;i++){
           A.h[i]=height[i]=h;
           double m=A.medium[i+1][1];
           v-=o[i]*(m-A.medium[i][1])*h;
           if(i<3){
               A.b[i]=red[i]=o[4+i]/m;
               h+=A.b[i]*v;
           }
       }
       for(int k=0;k<3;k++)goal[k]=A.row(k);
   }
};
static_assert(sizeof(DHRef)<=32*sizeof(double),"chart allocation");
struct DHGeometry{
   OAAxis<4>A;OARoot r;
   int mode;double low;
   DHD int solve(const DHRef&b,const double*o,const double*base,const double*g,int family){
       fillglassDH(A,g);
       for(int k=0;k<4;k++)A.h[k]=b.height[k];
       A.in=0.;A.out=b.M.c;
       for(int j=0;j<3;j++)A.b[j]=b.red[j];
       const int k[]={0,1,2};
       const double lo[]={2./g[1],1.e-6,2./g[4]};
       mode=family;
       int n=A.invert(k,lo,b.Z,b.goal,mode,r);
       low=r.minimum;
       return n;
   }
   DHD bool recover(int j,const DHRef&b,const double*G,double*S,double&df,double&dp){
       for(int k=0;k<3;k++){
           A.b[k]=b.red[k]/r.y(j,k);
           S[4+k]=A.b[k]*A.medium[k+1][1];
       }
       double ph[4];A.power(ph);
       for(int k=0;k<4;k++)S[k]=ph[k]/(A.medium[k+1][1]-A.medium[k][1]);
       S[7]=b.axis;S[8]=6.25;S[9]=b.f;
       Matrix6 m=train6(S,G[1],G[4]);
       df=fmax(fmax(fabs(m.a-b.M.a),fabs(m.d-b.M.d)),
               fmax(.01*fabs(m.b-b.M.b),100.*fabs(m.c-b.M.c)));
       double e=A.row(1)-b.goal[1],f=A.row(2)-b.goal[2];
       dp=mode?fmax(fabs(e),fabs(f)):fmax(fabs(e-f),fabs(A.row(0)-b.P));
       return isfinite(df+dp+S[0]+S[1]+S[2]+S[3]+S[4]+S[5]+S[6])&&df<1.e-8&&dp<1.e-10;
   }
};
DHD double finiteIdentityDH(const double*o,const double*g,const DHRef&b,int k){
   double h=1.,v=0.,sum=0.;
   for(int i=0;i<4;i++){
      int glass=3*(i/2);
      double lam=g[glass+k],n=g[glass+1],sgn=(i&1)?-1.:1.;
      sum-=sgn*o[i]*(lam-n)*b.height[i]*h;
      v-=sgn*o[i]*(lam-1.)*h;
      if(i<3){
          double d=o[4+i]/((i&1)?1.:lam);
          sum-=(d-b.red[i])*(b.height[i+1]-b.height[i])/b.red[i]*v;
          h+=v*d;
      }
   }
   return fabs(sum-b.M.a*v+b.M.c*h);
}
DHK void referenceDH(const double*state,const double*g,DHRef*chart,double*results,int*bad){
   int i=blockIdx.x;
   const double*G=g+6*i,*o=state+16*i;
   DHRef&b=chart[i];b.make(o,G);
   double err=fabs(b.P-b.goal[0]),near=0.,fin=0.,cs=1.e90,n1=0.,n2=0.;
   for(int j=0;j<2;j++){
      DHGeometry h;int n=h.solve(b,o,G,G,j);
      double best=1.e30;
      if(!j)n1=n;else n2=n;
      cs=fmin(cs,h.r.conditioning);
      for(int a=0;a<n;a++){
         double S[10],p,q,e=0.;
         if(!h.recover(a,b,G,S,p,q)){atomicAdd(bad,1);continue;}
         for(int k=0;k<=6;k++)e=fmax(e,fabs(S[k]-o[k])/(1.+fabs(o[k])));
         best=fmin(best,e);
      }
      near=fmax(near,best);
      const int k=j?2:0;
      const double step=2.e-4,dn=step*(G[k]-G[1]),dm=step*(G[k+3]-G[4]);
      Matrix6 p=train6(o,G[1]+dn,G[4]+dm),m=train6(o,G[1]-dn,G[4]-dm);
      double W=(b.M.a*(p.c-m.c)-b.M.c*(p.a-m.a))/(2.*step);
      err=fmax(err,fabs(W-b.goal[j+1]));
      fin=fmax(fin,finiteIdentityDH(o,G,b,k));
   }
   if(!(near<5.e-8&&err<2.e-10&&fin<5.e-13))atomicAdd(bad,1);
   double*q=results+i*8;q[0]=n1;q[1]=n2;q[2]=cs;q[3]=near;
   q[4]=err;q[5]=fin;q[6]=b.goal[1];q[7]=b.goal[2];
}
// Some axial constraints leave fewer than five survivors per original
// stratum. Pack the nonempty candidates IN CATALOGUE ORDER on the GPU and
// use balanced residue classes of their ordinals to avoid empty strata.
DHK void intervalsDH(int N,const int*roots,int*starts){
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(512*k>=N)return;
    int c=0;
    for(int i=512*k;i<N&&i<512*(k+1);i++)c+=roots[i]>=0;
    starts[k]=c;
}
DHK void prefixDH(int M,int*starts){
    int n=0;
    for(int i=0;i<M;i++){int z=starts[i];starts[i]=n;n+=z;}
    starts[M]=n;
}
DHK void compactDH(int N,const int*roots,const int*starts,int*pack){
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(512*k>=N)return;
    int c=starts[k];
    for(int i=512*k;i<N&&i<512*(k+1);i++)if(roots[i]>=0)pack[c++]=i;
}
