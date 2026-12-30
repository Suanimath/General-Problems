// Filtered, constrained Gauss-Newton. The small KKT system is solved
// entirely on the GPU, including negative dual steps and constraints entering.
constexpr int NS=2*NZ+1, NH=NZ*(NZ+1), NUMD=2, NLS=5, TRIALS=NUMD*NLS;
constexpr int LOGS=16;
constexpr double hfd=2.e-5;
KERNEL void variations(const Lens*src,Lens*test){
  int b=blockIdx.x,i=threadIdx.x;
  if(i>=NS)return;
  Lens&d=test[b*NS+i];d=src[b];
  if(i){
    double x[NZ];encode(d,x);
    x[(i-1)/2]+=(i%2?hfd:-hfd);
    chart(d,x);
  }
}
// Columns are paired at equal distance; when only one side can be
// traced the surviving side gives the one-sided derivative.
KERNEL void finite(const double*res,const double*con,const Quality*Q,
                   double*J,double*G,int*fail){
  int b=blockIdx.y,k=blockIdx.x,t=threadIdx.x;
  int base=b*NS,p=base+2*k+1,n=p+1;
  if(Q[p].bad)p=base;
  if(Q[n].bad)n=base;
  if((p==n||Q[base].bad)&&t==0)atomicAdd(&fail[b],1);
  double h=(p==base||n==base?hfd:2.*hfd);
  for(int i=t;i<NR;i+=blockDim.x)
    J[(b*NZ+k)*NR+i]=(res[p*NR+i]-res[n*NR+i])/h;
  if(t<NC)G[(b*NC+t)*NZ+k]=(con[p*NC+t]-con[n*NC+t])/h;
}
KERNEL void normal(const double*res,const double*J,double*H){
  int i=blockIdx.x,j=blockIdx.y,b=blockIdx.z,t=threadIdx.x;
  if(j<i)return;
  const double*x=J+(b*NZ+i)*NR;
  const double*y=j==NZ?res+b*NS*NR:J+(b*NZ+j)*NR;
  double h=0.;
  for(int k=t;k<NR;k+=blockDim.x)h=fma(x[k],y[k],h);
  double z=sumblock(h);
  if(t==0){
    H[b*NH+j*NZ+i]=(j==NZ?-z:z);
    if(i!=j&&j!=NZ)H[b*NH+i*NZ+j]=z;
  }
}
DEV double dot29(const double*x,const double*y){
  double v=0.;
  #pragma unroll
  for(int i=0;i<NZ;i++)v=fma(x[i],y[i],v);
  return v;
}
DEV double normscale(int arm){return arm?24.:1.;}
struct Step {
  double d[NZ],mu[NC],gain,mag,lm,nactive,niter,primal,duality,stationarity;
};
static_assert(sizeof(Step)==(NZ+NC+8)*sizeof(double),"step size");
constexpr int MAXA=NZ;
KERNEL void solve(const double*H,const double*G,const double*con,const int*fail,
                  const double*lm,Step*steps){
  // One block per (prescription, damping), 128 lanes. Keep normalized rows in registers.
  int b=blockIdx.x,arm=blockIdx.y,t=threadIdx.x;
  const double*h=H+b*NH,*g=G+b*NC*NZ,*c=con+b*NC*NS;
  Step&step=steps[b*NUMD+arm];
  double eta=lm[b]*normscale(arm);
  __shared__ double L[NZ][NZ+1],x[NZ],z[NZ],tmp[NZ],rhs[NC],u[NC],par[NC];
  __shared__ double W[MAXA][NZ+1],V[MAXA][MAXA+1],p[MAXA],dual[MAXA];
  __shared__ int active[MAXA], pos[NC],which,rank,stop,dropped;
  if(t<NC){pos[t]=-1;u[t]=0.;}
  if(t==0){rank=0;stop=fail[b];step.lm=eta;}
  if(t<NZ)x[t]=h[NZ*NZ+t];
  for(int k=t;k<NZ*NZ;k+=blockDim.x)L[k/NZ][k%NZ]=h[k]+(k/NZ==k%NZ?eta:0.);
  __syncthreads();
  for(int j=0;j<NZ;j++){
    if(t==j){
      if(!(L[j][j]>1.e-24))stop=1;
      L[j][j]=sqrt(fmax(1.e-24,L[j][j]));x[j]/=L[j][j];
    }
    __syncthreads();
    if(t>j&&t<NZ){L[t][j]/=L[j][j];x[t]-=x[j]*L[t][j];}
    __syncthreads();
    for(int k=t;k<NZ*NZ;k+=blockDim.x){
      int a=k/NZ,l=k%NZ;
      if(a>=l&&l>j)L[a][l]-=L[a][j]*L[l][j];
    }
    __syncthreads();
  }
  double a[NZ]={},sn=1.;
  if(t<NC){
    for(int k=0;k<NZ;k++){
      double y=g[t*NZ+k];
      for(int i=0;i<k;i++)y-=L[k][i]*a[i];
      a[k]=y/L[k][k];
    }
    sn=fmax(1.e-11,sqrt(dot29(a,a)));
    rhs[t]=(-c[t]-dot29(a,x))/sn;
    for(int i=0;i<NZ;i++)a[i]/=sn;
  }
  if(t<NZ)z[t]=0.;
  __syncthreads();
  int it=0;
  for(;it<60;it++){
    if(t<NC)par[t]=pos[t]<0?rhs[t]-dot29(a,z):-1.e100;
    __syncthreads();
    if(t==0){
      double best=1.e-11;which=-1;
      if(!stop&&rank<MAXA)for(int i=0;i<NC;i++)if(par[i]>best){which=i;best=par[i];}
      if(which>=0){pos[which]=rank;active[rank++]=which;}
    }
    __syncthreads();
    if(which<0)break;
    if(t==which)for(int j=0;j<NZ;j++)W[rank-1][j]=a[j];
    __syncthreads();
    for(int inner=0;inner<=MAXA;inner++){
      for(int k=t;k<rank*rank;k+=blockDim.x){
        int i=k/rank,j=k%rank;
        if(j<=i)V[i][j]=dot29(W[i],W[j])+(i==j?1.e-11:0.);
      }
      __syncthreads();
      if(t==0){
        for(int i=0;i<rank;i++){
          for(int j=0;j<=i;j++){
            double y=V[i][j];
            for(int l=0;l<j;l++)y-=V[i][l]*V[j][l];
            V[i][j]=i==j?sqrt(fmax(1.e-15,y)):y/V[j][j];
          }
          double y=rhs[active[i]];
          for(int j=0;j<i;j++)y-=V[i][j]*p[j];
          p[i]=y/V[i][i];
        }
        dropped=-1;double stepfrac=1.;
        for(int i=rank-1;i>=0;i--){
          double y=p[i];
          for(int j=i+1;j<rank;j++)y-=V[j][i]*dual[j];
          dual[i]=y/V[i][i];
          if(dual[i]<0.){
            double w=u[active[i]],alpha=w/(w-dual[i]);
            if(alpha<stepfrac){dropped=i;stepfrac=alpha;}
          }
        }
        for(int i=0;i<rank;i++){
          int j=active[i];u[j]=fmax(0.,u[j]+stepfrac*(dual[i]-u[j]));
        }
        if(dropped>=0){
          int j=active[dropped];u[j]=0.;pos[j]=-1;rank--;
          if(dropped!=rank){j=active[rank];active[dropped]=j;pos[j]=dropped;}
        }
      }
      __syncthreads();
      if(dropped<0)break;
      if(t<NZ&&dropped!=rank)W[dropped][t]=W[rank][t];
      __syncthreads();
      if(!rank)break;
    }
    if(t<NZ){
      double y=0.;
      for(int i=0;i<rank;i++)y=fma(W[i][t],u[active[i]],y);
      z[t]=y;
    }
    __syncthreads();
  }
  if(t<NC)step.mu[t]=u[t]/sn;
  if(t==0){
    double nm=0.,gain=0.;
    for(int j=NZ-1;j>=0;j--){
      double y=x[j]+z[j];
      for(int i=j+1;i<NZ;i++)y-=L[i][j]*tmp[i];
      step.d[j]=tmp[j]=stop?0.:y/L[j][j];
      gain+=tmp[j]*h[NZ*NZ+j];nm=fmax(nm,fabs(tmp[j]));
    }
    step.gain=gain;step.mag=nm;step.nactive=rank;step.niter=it;
  }
  __syncthreads();
  double slack=t<NC?c[t]+dot29(g+t*NZ,tmp):0.;
  double primal=sumblock(fmax(0.,-slack)),comp=sumblock(t<NC?fabs(slack*step.mu[t]):0.);
  double e=0.;
  if(t<NZ){
    e=dot29(h+t*NZ,tmp)+eta*tmp[t]-h[NZ*NZ+t];
    for(int i=0;i<NC;i++)e-=step.mu[i]*g[i*NZ+t];
  }
  double err=sumblock(fabs(e));
  if(t==0){step.primal=primal;step.duality=comp;step.stationarity=err;}
}
DEV double fraction(const Step&s,double limit,int k){
  return fmin(1.,limit/fmax(1.e-24,s.mag))/(double)(1<<k);
}
KERNEL void trial(const Lens*L,Lens*T,const Step*steps,double limit){
  int b=blockIdx.x,k=threadIdx.x;
  if(k>=TRIALS)return;
  Lens&v=T[b*TRIALS+k];v=L[b];
  const Step&s=steps[b*NUMD+k/NLS];
  double f=fraction(s,limit,k%NLS),x[NZ];encode(v,x);
  for(int i=0;i<NZ;i++)x[i]+=f*s.d[i];
  chart(v,x);
}
DEV bool feasible(const Quality&y){
  return !y.bad&&y.slack>=-1.0e-7&&y.walk>0.;
}
KERNEL void select0(Lens*L,const Lens*T,const Quality*Q,const double*C,const Quality*P,const double*D,
                    const Step*steps,const int*fail,double limit,double*lm,double*log,
                    Lens*best,Quality*bestq,double lambdaMin){
  int b=blockIdx.x;
  const Quality&y=Q[b*NS];const double*c=C+b*NS*NC;
  double*rec=log+b*LOGS;
  double gain=0.,alpha=0.,factor=6.,np=0.,score=y.v,slack=y.slack;
  int use=-1,numBad=0;
  if(feasible(y)&&y.v<bestq[b].v){best[b]=L[b];bestq[b]=y;}
  for(int k=0;k<TRIALS;k++){
    int i=TRIALS*b+k;
    auto&p=P[i];const double*d=D+i*NC;
    auto&s=steps[b*NUMD+k/NLS];
    if(p.bad||fail[b]){numBad++;continue;}
    if(feasible(p)&&p.v<bestq[b].v){best[b]=T[i];bestq[b]=p;}
    double f=fraction(s,limit,k%NLS);
    double delta=.5*(y.v-p.v);
    for(int j=0;j<NC;j++)
      delta+=fmax(3.e-6,1.38*s.mu[j])*(fmin(0.,d[j])-fmin(0.,c[j]));
    if(delta>gain&&delta>1.e-10*f*fabs(s.gain)){
      gain=delta;alpha=f;factor=normscale(k/NLS)*(f>=.80?.36:f<.32?2.:.87);
      use=k;score=p.v;slack=p.slack;
    }
  }
  if(use>=0)L[b]=T[b*TRIALS+use];
  auto &a=steps[b*NUMD+(use>=0?use/NLS:0)];
  rec[0]=y.v;rec[1]=y.slack;rec[2]=score;rec[3]=slack;rec[4]=gain;
  rec[5]=alpha;rec[6]=a.lm;rec[7]=a.mag;rec[8]=a.nactive;rec[9]=a.niter;
  rec[10]=a.primal;rec[11]=a.duality;rec[12]=a.stationarity;rec[13]=numBad;
  rec[14]=fail[b];rec[15]=bestq[b].v;
  lm[b]=fmin(1.e2,fmax(lm[b]*factor,lambdaMin));
}
KERNEL void reset0(Quality*bestq,double*lm,double initial){
  int b=blockIdx.x;
  bestq[b]={};bestq[b].bad=1.;bestq[b].v=1.e3;lm[b]=initial;
}
KERNEL void winner(const Quality*Q,int n,double*out){
  int win=-1;
  for(int i=0;i<n;i++)if(feasible(Q[i])&&(win<0||Q[win].v>Q[i].v))win=i;
  out[0]=win;
}
