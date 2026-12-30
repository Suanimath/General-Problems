// Include after r6lag.cu. Off-diagonal blocks are bilinear statistics.
// Using means here is exact for independent catalogue choices, not a
// convex-hull approximation to the diagonal entries.
constexpr int MDIM=24;
struct Code6 {double x[4],cost;};
D int selectmask(int a){
  for(int j=0;j<64;j++)if(__popc(j)>=3&&a--==0)return j;
  return -1;
}
extern "C" __global__ void r6cross(const double*R,const double*S,double rate,double eta,double*mat){
  int i=threadIdx.x,j=blockIdx.x;
  if(i>=MDIM)return;
  double v=0.;
  int u=(i/4)*3+i%4,w=(j/4)*3+j%4;
  if(i%4==3&&j%4==3)v=2.*rate;
  if(i%4!=3&&j%4!=3){
     v=.5*(R[u*RM+w]+R[w*RM+u]);
     for(int k=0;k<RX;k++)v+=2.*eta*S[k*RM+u]*S[k*RM+w];
  }
  mat[i*MDIM+j]=v;
}
extern "C" __global__ void r6table(const double*anchor,const double*g,const int*keep,
    int n,const double*grad,const double*mat,double trust,Code6*c){
  int i=blockIdx.x*blockDim.x+threadIdx.x,k=blockIdx.y;
  if(i>=n)return;
  Code6 a={};
  for(int j=0;j<3;j++)a.x[j]=g[3*i+j]-anchor[24+k*3+j];
  a.x[3]=matdist(a.x);
  if(!keep[i]||a.x[3]>=trust*trust||a.x[3]<1.e-19)a.cost=1.e60;
  else for(int j=0;j<4;j++){
     double t=j==3?0.:grad[3*k+j];
     for(int h=0;h<4;h++)t+=.5*mat[(4*k+j)*MDIM+4*k+h]*a.x[h];
     a.cost+=t*a.x[j];
  }
  c[k*n+i]=a;
}
D double pairEnergy6(const double*mat,const double*u,const double*uni){
  double cost=0.;
  for(int i=0;i<6;i++){
     cost+=uni[i];
     for(int j=4*i;j<4*i+4;j++){
        double t=0.;for(int k=0;k<4*i;k++)t+=mat[j*MDIM+k]*u[k];
        cost+=t*u[j];
     }
  }
  return cost;
}
D double column6(const Code6&c,const double*z){
  return c.cost+c.x[0]*z[0]+c.x[1]*z[1]+c.x[2]*z[2]+c.x[3]*z[3];
}
extern "C" __global__ void r6cool(const Code6*C,int n,const double*mat,int sweeps,
    int finish,double T,int*ids,double*report){
  int t=threadIdx.x,b=blockIdx.x,h=blockIdx.y,j0=blockIdx.z;
  int mask=selectmask(b),r=(j0*42+b)*2+h;
  double*dst=report+4*r;
  __shared__ double mean[MDIM],unary[6],row[4],qa[MDIM*MDIM];
  __shared__ int valid;
  for(int j=t;j<MDIM*MDIM;j+=blockDim.x)qa[j]=mat[j];
  if(t<MDIM)mean[t]=0.;
  if(t<6){unary[t]=0.;ids[6*r+t]=-1;}
  if(!t){valid=1;dst[0]=mask;}
  __syncthreads();
  for(int it=0;it<sweeps+finish;it++){
    double thermal=h&&it<sweeps?T*exp(-1.1*it):0.;
    for(int o=0;o<6;o++){
      int k=((j0%2?5-o:o)+j0/2+it)%6;
      if(!(mask>>k&1))continue;
      if(t<4){
        double v=0.;
        for(int f=0;f<MDIM;f++)if(f/4!=k)v+=qa[(4*k+t)*MDIM+f]*mean[f];
        row[t]=v;
      }
      __syncthreads();
      int id=-1;double best=1.e50;
      const Code6*table=C+k*n;
      for(int j=t;j<n;j+=blockDim.x){
        double z=column6(table[j],row);
        if(z<best){best=z;id=j;}
      }
      minblock(best,id);
      if(id<0){if(!t)valid=0;continue;}
      if(thermal>0.){
        double e=0.,sum=0.,u[4]={};
        for(int j=t;j<n;j+=blockDim.x){
          const auto&c=table[j];if(c.cost>=1.e40)continue;
          double z=column6(c,row);
          double wt=exp(fmin(0.,(best-z)/thermal));
          sum+=wt;e+=wt*c.cost;
          for(int m=0;m<4;m++)u[m]+=wt*c.x[m];
        }
        sum=sumblock(sum);e=sumblock(e);
        for(int m=0;m<4;m++)u[m]=sumblock(u[m]);
        if(!t){
          for(int m=0;m<4;m++)mean[4*k+m]=u[m]/sum;
          unary[k]=e/sum;
        }
      }else if(!t){
        for(int m=0;m<4;m++)mean[4*k+m]=table[id].x[m];
        unary[k]=table[id].cost;
        ids[6*r+k]=id;
      }
      __syncthreads();
    }
    if(!t&&(it==sweeps-1||it==sweeps||it==sweeps+finish-1)){
      double v=valid?pairEnergy6(qa,mean,unary):1.e60;
      if(it==sweeps-1)dst[1]=v;
      if(it==sweeps)dst[2]=v;
      if(it==sweeps+finish-1)dst[3]=v;
    }
    __syncthreads();
  }
}
extern "C" __global__ void r6mixedLift(const double*anchor,const double*g,
      const int*ids,const double*report,int variants,const double*S,const double*grad,
      const double*R,const double*A,const double*mu,double frac,double trust,double rate,
      double eta,double*states,double*stats){
   int b=blockIdx.x,f=b/2;
   int best=b;
   for(int j=1;j<variants;j++){
      int i=j*84+b;
      if(report[4*i+3]<report[4*best+3])best=i;
   }
   const double*q=report+4*best;
   double*z=states+b*STRIDE,*out=stats+14*b;
   for(int j=0;j<STRIDE;j++)z[j]=anchor[j];
   z[48]=.01;z[49]=0.;z[50]=f;z[51]=b%2;z[52]=0.;z[53]=0.;
   for(int j=0;j<4;j++)out[j]=q[j];
   double d[RM]={},sn=0.,mx=0.,dst=0.,muMin=1.e55,lin=0.,quad=0.,slack=1.e50;
   for(int k=0;k<6;k++){
      int i=ids[6*best+k];
      if(i<0)continue;
      z[42+k]=i;
      for(int m=0;m<3;m++){
        int j=3*k+m;
        z[24+j]=g[3*i+m];d[j]=z[24+j]-anchor[24+j];
      }
      dst+=matdist(d+3*k);
   }
   double dx[RK]={};
   for(int i=0;i<RK;i++){
     for(int j=0;j<RM;j++)dx[i]+=S[i*RM+j]*d[j];
     if(i<RX){sn+=dx[i]*dx[i];mx=fmax(mx,fabs(dx[i]));}
     else muMin=fmin(muMin,mu[i-RX]+dx[i]);
   }
   for(int i=0;i<RM;i++){
     lin+=d[i]*grad[i];
     for(int j=0;j<RM;j++)quad+=.5*d[i]*R[i*RM+j]*d[j];
   }
   for(int j=0;j<CNUM;j++){
     const double*a=A+j*RC;
     double v=a[0];for(int i=0;i<RX;i++)v+=a[1+i]*dx[i];
     for(int i=0;i<RM;i++)v+=a[1+RX+i]*d[i];
     slack=fmin(slack,v);
   }
   double amp=fmin(frac,1.75*trust/fmax(1.e-15,mx));
   for(int i=0;i<RX;i++)z[i+1]+=amp*step_scale(i+1)*dx[i];
   out[4]=lin;out[5]=quad;out[6]=sqrt(dst);out[7]=muMin;out[8]=mx;out[9]=slack;
   out[10]=fabs(lin+quad+rate*dst*dst+eta*sn-q[3]);out[11]=amp;out[12]=best/84;
   out[13]=q[3]-q[1];
   if(q[3]>1.e40||out[10]>1.e-9||out[13]>1.e-10)z[48]=-1.;
}
