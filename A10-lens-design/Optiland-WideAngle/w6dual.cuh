// The relaxed geometry problem has H = J'J + eta I and raw slack s(d).
// A nonnegative dual vector u gives a valid one-dimensional dual bound
// max(0, -u's)^2 / ||L^{-1}A'u||^2, H=L L'.  It does not require a
// correct active set or even convergence of the source QP.
constexpr int NREC=19;
DEV double inner6(const double *x,const double *y){
  double z=0.;
  #pragma unroll
  for(int j=0;j<6;j++)z=fma(x[j],y[j],z);
  return z;
}
// Separate each cut into two univariate glass lookups, with the triple
// offset absorbed by the left table. Layout is [triple,cut,side,row].
KERNEL void cuttable(const double*cuts,const Term*T,const Edge*edges,
                     int n,int stride,int cursor,double*table){
  int i=blockIdx.x*blockDim.x+threadIdx.x,b=blockIdx.y,t=blockIdx.z+cursor;
  if(i>=n)return;
  int k=b*stride+t;
  const double *c=cuts+k*MS;
  auto e=edges+(b*2*n+i);
  table[(2*k)*n+i]=mul31(c,T[b].cen)+inner6(c+1,e->a);
  table[(2*k+1)*n+i]=inner6(c+19,e[n].a);
}
KERNEL void lowerpick(const Term*T,const Edge*edges,const double*table,int n,int stride,
                      int cursor,int omit_base,Pick*group){
  int i=blockIdx.x,k=blockIdx.y,t=threadIdx.x;
  const Edge*pool=edges+2*n*k;
  Edge a=pool[i];
  int right=-1;double best=1.e5;
  double base=T[k].price+a.price;
  bool same=omit_base&&inner6(a.a,a.a)<1.e-19;
  if(same)for(int h=1;h<MS;h++)same&=fabs(T[k].cen[h])<1.e-10;
  for(int j=t;j<n;j+=blockDim.x){
    auto e=pool[n+j];
    double v=base+e.price+inner6(a.b,e.a);
    if(v>=best||e.price>1.e4||(same&&inner6(e.a,e.a)<1.e-19))continue;
    double bound=0.;
    for(int h=0;h<cursor;h++){
      const double *c=table+2*n*(stride*k+h);
      bound=fmax(bound,c[i]+c[n+j]);
    }
    v+=bound*bound;
    if(v<best){best=v;right=j;}
  }
  bestwarp(best,right);
  if((t&31)==0)group[(k*n+i)*(blockDim.x>>5)+(t>>5)]={best,i,right};
}
KERNEL void instantiate(const Pick*P,int keep,int groups,const Term*T,const Edge*E,int n,
    const double*H,const double*G,const double*B,const double*cross,const Step*reference,
    double*localH,double*localG,double*localC,double*lm,double*delta,int*fail){
  int t=threadIdx.x,i=blockIdx.x,j=i/keep,b=j/groups;
  __shared__ double d[MS];
  if(t<MS){
    const auto&p=P[i];
    const auto*e=E+2*j*n;
    d[t]=t>=1&&t<=6?e[p.left].a[t-1]:t>=19&&t<=24?e[n+p.right].a[t-19]:T[j].cen[t];
    delta[i*MS+t]=d[t];
  }
  __syncthreads();
  if(!t){lm[i]=reference[b*NUMD].lm;fail[i]=P[i].cost>1.e4;}
  for(int a=t;a<NZ*NZ;a+=blockDim.x)localH[i*NH+a]=H[b*NH+a];
  for(int a=t;a<NC*NZ;a+=blockDim.x)localG[i*NC*NZ+a]=G[b*NC*NZ+a];
  if(t<NC){
    double v=0.;
    for(int h=0;h<MS;h++)v=fma(B[(b*MS+h)*NC+t],d[h],v);
    localC[i*NS*NC+t]=v;
  }
  if(t<NZ){
    double v=0.;
    for(int h=0;h<MS;h++)v=fma(cross[(b*MS+h)*NZ+t],d[h],v);
    localH[i*NH+NZ*NZ+t]=-v;
  }
}
KERNEL void makecut(const Pick*pick,const double*H,const double*G,const double*C0,
                  const double*Q,const double*X,const double*delta,const Step*solution,
                  int keep,int groups,int stride,int cursor,double*cuts,double*rows){
  int i=blockIdx.x,t=threadIdx.x,k=i/keep,b=k/groups,slot=k*stride+cursor+i%keep;
  const auto&s=solution[i*NUMD];
  const double*d=delta+i*MS,*h=H+b*NH;
  __shared__ double L[NZ][NZ+1],u[NC],num[MS],du[NZ],dx[NZ],norm;
  if(t<NC)u[t]=fmax(0.,s.mu[t]);
  __syncthreads();
  if(t<MS){
    double a=0.;
    for(int j=0;j<NC;j++)a=fma(u[j],C0[(b*MS+t)*NC+j],a);
    num[t]=-a;
  }
  if(t<NZ){
    double v=0.;
    for(int j=0;j<NC;j++)v=fma(u[j],G[(b*NC+j)*NZ+t],v);
    du[t]=v;
    v=s.d[t];for(int j=0;j<MS;j++)v-=d[j]*X[(b*MS+j)*NZ+t];
    dx[t]=v;
  }
  __syncthreads();
  if(!t){
    double cost=0.,distance=0.;
    for(int j=0;j<NZ;j++){
      for(int m=0;m<=j;m++){
        double v=h[j*NZ+m]+(j==m?s.lm:0.);
        for(int f=0;f<m;f++)v-=L[j][f]*L[m][f];
        L[j][m]=j==m?sqrt(fmax(1.e-24,v)):v/L[m][m];
      }
      double v=du[j];for(int l=0;l<j;l++)v-=L[j][l]*du[l];
      du[j]=v/L[j][j];
      distance+=dx[j]*(dot29(h+j*NZ,dx)+s.lm*dx[j]);
    }
    norm=sqrt(dot29(du,du));
    for(int f=0;f<MS;f++)cost+=d[f]*mul31(Q+(b*MS+f)*MS,d);
    double*row=rows+slot*NREC;
    double scale=norm>1.e-15?1./norm:0.;
    double lb=cost+sq(fmax(0.,mul31(num,d)*scale));
    row[0]=pick[i].left;row[1]=pick[i].right;row[2]=pick[i].cost;
    row[3]=cost;row[4]=cost+distance;row[5]=lb;row[6]=row[4]-lb;
    row[7]=s.primal;row[8]=s.duality;row[9]=s.stationarity;
    row[10]=s.nactive;row[11]=s.niter;row[12]=s.mag;row[13]=norm;
    row[14]=s.lm;row[15]=(s.primal<2.e-6&&s.duality<1.e-8&&s.stationarity<2.e-8&&
       fabs(row[6])<5.e-8&&row[4]>0.&&row[4]<1.&&pick[i].cost<1.e4);
    row[16]=b;row[17]=k%groups;row[18]=cursor+i%keep;
  }
  __syncthreads();
  if(t<MS)cuts[slot*MS+t]=norm>1.e-15?num[t]/norm:0.;
}
KERNEL void recover(const Glass*cat,const int*triples,const Lens*base,const Step*solution,
             const Pick*picks,int keep,int groups,int stride,int cursor,Lens*target){
  int i=blockIdx.x,k=i/keep,b=k/groups,t=k%groups;
  const Pick p=picks[i];
  int which[5]={p.left,triples[3*t],triples[3*t+1],p.right,triples[3*t+2]};
  Lens v=base[b];
  for(int h=0;h<NA;h++)subst(v,slot(h),cat[which[h]]);
  double x[NZ];encode(v,x);
  auto s=solution[i*NUMD];for(int j=0;j<NZ;j++)x[j]+=s.d[j];chart(v,x);
  target[k*stride+cursor+i%keep]=v;
}
// Authenticated here means only small numerical residuals in this damped
// local QP. The true problem is re-evaluated on rays and may reject it.
KERNEL void choose_dual(const double*rows,int stride,int keep,int*ids,double*stats){
  int k=blockIdx.x,id=-1,count=0;
  double best=1.e5,low=0.;
  const double *r=rows+k*stride*NREC;
  for(int j=0;j<stride;j++){
    const double*p=r+j*NREC;
    if(j%keep==0)low=fmax(low,p[2]);
    if(p[15]){
      count++;
      if(p[4]<best){best=p[4];id=j;}
    }
  }
  ids[k]=id;
  stats[4*k]=low;stats[4*k+1]=best;stats[4*k+2]=id>=0?best-low:1.e5;
  stats[4*k+3]=count;
}
