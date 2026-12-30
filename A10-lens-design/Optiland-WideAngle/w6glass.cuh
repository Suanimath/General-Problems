// Spectral perturbation columns of the joint merit. The E1/E3/E8
// filters remain real. Slots are E2,E4,E5,E6,E7 (0 based below).
constexpr int NA=5,MP=6*NA,MS=MP+1;
constexpr double dm=2.e-5;
struct Glass {double n[3],a[3];};
DEV int slot(int i){return i==0?1:i+2;}
DEV Glass material(const Lens&v,int k){
  Glass g;
  for(int j=0;j<3;j++){g.n[j]=v.n[3*k+j];g.a[j]=v.al[3*k+j];}
  return g;
}
DEV void coords(const Glass&g,double*q){
  double w=1./(g.n[1]-1.);
  q[0]=5.*w;
  q[1]=50.*(g.n[0]-g.n[2])*w;
  q[2]=1350.*(.3*g.n[0]-g.n[1]+.7*g.n[2])*w;
  for(int i=0;i<3;i++)q[i+3]=g.a[i];
}
DEV Glass raw(const double*q){
  double u=5./q[0],v=q[1]/50.,w=q[2]/1350.;
  return {{1.+u*(1.+w+.7*v),1.+u,1.+u*(1.+w-.3*v)},{q[3],q[4],q[5]}};
}
DEV void subst(Lens&L,int k,const Glass&g){
  double n=L.n[3*k+1],m=g.n[1],ratio=(n-1.)/(m-1.);
  if(k!=3)L.a[2*k]*=ratio;
  L.a[2*k+1]*=ratio;
  L.a[16+2*k]*=m/n;
  for(int i=0;i<3;i++){L.n[3*k+i]=g.n[i];L.al[3*k+i]=g.a[i];}
}
KERNEL void spectrum(const Lens*src,Lens*raws){
  int b=blockIdx.x,i=threadIdx.x;
  if(i>=2*MP)return;
  Lens&d=raws[b*(2*MP)+i];d=src[b];
  int k=slot(i/12);
  Glass g=material(d,k);double q[6];
  coords(g,q);q[(i/2)%6]+=(i&1?-dm:dm);
  subst(d,k,raw(q));
  double z[NZ];encode(d,z);chart(d,z);
}
KERNEL void spectJ(const double*r,const double*c,const Quality*y,const double*r0,const double*c0,
                      double*D,double*B,int*fail){
  int b=blockIdx.y,k=blockIdx.x,t=threadIdx.x;
  double *d=D+(b*MS+k)*NR,*e=B+(b*MS+k)*NC;
  if(k==0){
    for(int i=t;i<NR;i+=blockDim.x)d[i]=r0[b*NS*NR+i];
    if(t<NC)e[t]=c0[b*NS*NC+t];
    return;
  }
  int p=b*(2*MP)+(k-1)*2,n=p+1;
  if((y[p].bad||y[n].bad)&&t==0)atomicAdd(&fail[b],1);
  for(int i=t;i<NR;i+=blockDim.x)d[i]=(r[p*NR+i]-r[n*NR+i])/(2.*dm);
  if(t<NC)e[t]=(c[p*NC+t]-c[n*NC+t])/(2.*dm);
}
KERNEL void mixed(const double*J,const double*D,double*cross){
  int j=blockIdx.x,k=blockIdx.y,b=blockIdx.z,t=threadIdx.x;
  const double*x=J+(b*NZ+j)*NR,*y=D+(b*MS+k)*NR;
  double s=0.;
  for(int i=t;i<NR;i+=blockDim.x)s=fma(x[i],y[i],s);
  s=sumblock(s);
  if(t==0)cross[(b*MS+k)*NZ+j]=s;
}
// Factor of the Lagrangian normal matrix with positive geometry damping.
// The retained contacts are held for ranking. Nonlinear polishing re-solves
// all inequalities, including contacts that did not bind in this model.
KERNEL void response(const double*H,const double*G,const double*B,const double*cross,
                     const Step*directions,int mode,double*X,double*dualMap,double*info){
  int b=blockIdx.x,t=threadIdx.x;
  const Step&base=directions[b*NUMD];
  const double*h=H+b*NH,*A=G+b*NC*NZ;
  __shared__ double L[NZ][NZ+1],W[MAXA][NZ+1],scale[MAXA],V[MAXA][MAXA+1];
  __shared__ int active[MAXA],ma;
  if(t==0){
    ma=0;
    for(int j=0;j<NC&&ma<MAXA;j++){
      if((mode==1&&base.mu[j]>1.e-10)||(mode==2&&B[b*MS*NC+j]<1.e-6))active[ma++]=j;
    }
    for(int i=0;i<NZ;i++)for(int j=0;j<=i;j++){
      double s=h[i*NZ+j]+(i==j?base.lm:0.);
      for(int k=0;k<j;k++)s-=L[i][k]*L[j][k];
      L[i][j]=i==j?sqrt(fmax(1.e-24,s)):s/L[j][j];
    }
    info[3*b]=ma;
  }
  __syncthreads();
  if(t<ma){
    for(int i=0;i<NZ;i++){
      double s=A[active[t]*NZ+i];
      for(int j=0;j<i;j++)s-=L[i][j]*W[t][j];
      W[t][i]=s/L[i][i];
    }
    scale[t]=fmax(1.e-11,sqrt(dot29(W[t],W[t])));
    for(int i=0;i<NZ;i++)W[t][i]/=scale[t];
  }
  __syncthreads();
  if(t==0){
    double piv=1.;
    for(int i=0;i<ma;i++)for(int j=0;j<=i;j++){
      double s=dot29(W[i],W[j])+(i==j?1.e-11:0.);
      for(int k=0;k<j;k++)s-=V[i][k]*V[j][k];
      if(i==j)piv=fmin(piv,s);
      V[i][j]=i==j?sqrt(fmax(1.e-15,s)):s/V[j][j];
    }
    info[3*b+1]=piv;
  }
  __syncthreads();
  if(t>=MS)return;
  int j=b*MS+t;
  double x[NZ],m[MAXA];
  for(int i=0;i<NZ;i++){
    double y=-cross[j*NZ+i];
    for(int k=0;k<i;k++)y-=L[i][k]*x[k];
    x[i]=y/L[i][i];
  }
  for(int i=0;i<ma;i++){
    double v=-B[j*NC+active[i]]/scale[i]-dot29(W[i],x);
    for(int k=0;k<i;k++)v-=V[i][k]*m[k];
    m[i]=v/V[i][i];
  }
  for(int i=ma-1;i>=0;i--){
    double v=m[i];
    for(int k=i+1;k<ma;k++)v-=V[k][i]*m[k];
    m[i]=v/V[i][i];
    for(int k=0;k<NZ;k++)x[k]+=W[i][k]*m[i];
    dualMap[j*NC+active[i]]=m[i]/scale[i];
  }
  double diff=0.;
  for(int i=NZ-1;i>=0;i--){
    double v=x[i];
    for(int k=i+1;k<NZ;k++)v-=L[k][i]*x[k];
    x[i]=v/L[i][i];X[j*NZ+i]=x[i];
    if(t==0)diff=fmax(diff,fabs(x[i]-base.d[i]));
  }
  if(t==0)info[3*b+2]=diff;
}
KERNEL void pushforward(const double*J,const double*G,const double*D,const double*B,const double*X,
                        double*R,double*C){
  int t=threadIdx.x,k=blockIdx.x,b=blockIdx.y,j=b*MS+k;
  for(int i=t;i<NR;i+=blockDim.x){
    double s=D[j*NR+i];
    for(int a=0;a<NZ;a++)s=fma(X[j*NZ+a],J[(b*NZ+a)*NR+i],s);
    R[j*NR+i]=s;
  }
  if(t<NC)C[j*NC+t]=B[j*NC+t]+dot29(G+(b*NC+t)*NZ,X+j*NZ);
}
KERNEL void metric(const double*R,const double*X,const Step*steps,double xi,double*Q){
  int t=threadIdx.x,i=blockIdx.x,j=blockIdx.y,b=blockIdx.z;
  if(i>j)return;
  int u=b*MS+i,v=b*MS+j;
  double s=0.;
  for(int l=t;l<NR;l+=blockDim.x)s=fma(R[u*NR+l],R[v*NR+l],s);
  s=sumblock(s);
  if(t==0){
    s+=steps[b*NUMD].lm*dot29(X+u*NZ,X+v*NZ);
    if(i==j&&i>0){
      const double scale[6]={1.,.5,.5,.01,.01,.01};
      s+=xi/sq(scale[(i-1)%6]);
    }
    Q[u*MS+j]=Q[v*MS+i]=s;
  }
}
// Contraction of the reduced quadratic for E2 times E6. Each ordered
// (E4,E5,E7) triple reuses the same 6x6 coupling. No Cartesian host loop.
struct Term {double cen[MS],price;};
struct Edge {double a[6],b[6],price;};
struct Pick {double cost;int left,right;};
KERNEL void usable(const Glass*cat,int n,int*ok,int extended){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n)return;
  const Glass&g=cat[i];
  bool valid=true;
  for(int t=0;t<3;t++)
    valid&=(g.n[t]>1.1&&g.a[t]>=0.&&(extended||g.a[t]<.022));
  if(valid)for(int j=0;j<i;j++){
    if(fabs(cat[j].n[1]-g.n[1])>1.e-11)continue;
    bool alias=true;
    for(int t=0;t<3;t++)alias&=fabs(cat[j].n[t]-g.n[t])<1.e-11&&fabs(cat[j].a[t]-g.a[t])<1.e-11;
    if(alias){valid=false;break;}
  }
  ok[i]=valid;
}
DEV void offset(const Lens&L,int a,const Glass&g,double*d){
  int k=slot(a);double q[6];
  coords(material(L,k),q);coords(g,d);
  for(int j=0;j<6;j++)d[j]-=q[j];
}
DEV double mul31(const double*A,const double*x){
  double v=0.;for(int j=0;j<MS;j++)v=fma(x[j],A[j],v);
  return v;
}
KERNEL void fixed3(const Glass*cat,const int*triple,const Lens*L,const double*Q,Term*terms){
  int a=blockIdx.x,b=blockIdx.y;
  auto&v=terms[b*gridDim.x+a];
  v.cen[0]=1.;
  for(int j=1;j<MS;j++)v.cen[j]=0.;
  for(int f=0;f<3;f++){
    int s=f<2?f+1:4;
    offset(L[b],s,cat[triple[a*3+f]],v.cen+1+6*s);
  }
  double h=0.;
  for(int i=0;i<MS;i++)h+=v.cen[i]*mul31(Q+(b*MS+i)*MS,v.cen);
  v.price=h;
}
KERNEL void edges(const Glass*cat,const int*ok,int n,const Lens*L,const double*Q,const Term*terms,Edge*es){
  int ij=blockIdx.x*blockDim.x+threadIdx.x,b=blockIdx.z,k=b*gridDim.y+blockIdx.y;
  if(ij>=2*n)return;
  int a=ij<n?0:3,i=ij%n;
  auto&e=es[2*n*k+ij];
  offset(L[b],a,cat[i],e.a);
  double v=0.;
  for(int j=0;j<6;j++){
    const double*row=Q+(b*MS+1+6*a+j)*MS;
    double u=2.*mul31(row,terms[k].cen),r=0.;
    for(int t=0;t<6;t++){
      u=fma(row[1+6*a+t],e.a[t],u);
      if(a==0)r=fma(row[19+t],2.*e.a[j],r);
    }
    v=fma(u,e.a[j],v);
  }
  for(int j=0;j<6;j++){
    double u=0.;
    for(int t=0;t<6;t++)u=fma(2.*e.a[t],Q[(b*MS+1+t)*MS+19+j],u);
    e.b[j]=u;
  }
  e.price=ok[i]?v:1.e6;
}
DEV void bestwarp(double&v,int&i){
  for(int k=16;k;k>>=1){
    double s=__shfl_down_sync(0xffffffffu,v,k);
    int j=__shfl_down_sync(0xffffffffu,i,k);
    if(s<v||(s==v&&j<i)){v=s;i=j;}
  }
}
KERNEL void pairscan(const Term*terms,const Edge*es,int n,Pick*top){
  int i=blockIdx.x,k=blockIdx.y,t=threadIdx.x;
  const Edge*pool=es+2*n*k;
  Edge a=pool[i];
  int right=-1;double best=1.e5;
  for(int j=t;j<n;j+=blockDim.x){
    Edge e=pool[n+j];double v=e.price;
    #pragma unroll
    for(int r=0;r<6;r++)v=fma(e.a[r],a.b[r],v);
    if(v<best){best=v;right=j;}
  }
  bestwarp(best,right);
  if((t&31)==0)top[(k*n+i)*(blockDim.x>>5)+(t>>5)]={terms[k].price+a.price+best,i,right};
}
// Select without replacement per anchor and fixed triple. Compare the model
// to its true constraints later, after the power-preserving lift.
KERNEL void kmin(Pick*pool,int count,int keep,Pick*selected){
  int t=threadIdx.x,b=blockIdx.x;
  __shared__ double costs[8];__shared__ int positions[8];
  for(int j=0;j<keep;j++){
    int wi=-1;double val=1.e6;
    for(int i=t;i<count;i+=blockDim.x){
      double a=pool[b*count+i].cost;
      if(a<val){val=a;wi=i;}
    }
    bestwarp(val,wi);
    if((t&31)==0){costs[t>>5]=val;positions[t>>5]=wi;}
    __syncthreads();
    if(t==0){
      wi=positions[0];val=costs[0];
      for(int i=1;i<8;i++)if(costs[i]<val){wi=positions[i];val=costs[i];}
      if(wi>=0){
        selected[b*keep+j]=pool[b*count+wi];
        pool[b*count+wi].cost=1.e9;
      }else selected[b*keep+j]={1.e6,0,0};
    }
    __syncthreads();
  }
}
constexpr int NMETA=13;
KERNEL void materialize(const Glass*cat,const int*triples,const Lens*original,const Pick*choice,
                       const double*X,const double*C,const double*dual,Lens*start,Lens*target,double*meta){
  int j=blockIdx.x,b=blockIdx.z,tr=blockIdx.y,i=(b*gridDim.y+tr)*gridDim.x+j;
  const Pick&winner=choice[i];
  int which[5]={winner.left,triples[tr*3],triples[tr*3+1],winner.right,triples[tr*3+2]};
  const Lens&L=original[b];
  start[i]=L;Lens&v=target[i];v=L;
  double d[MS]={};d[0]=1.;
  double*row=meta+i*NMETA;
  for(int a=0;a<5;a++){
    row[a]=which[a];
    auto&g=cat[which[a]];
    offset(L,a,g,d+1+6*a);
    subst(v,slot(a),g);
  }
  double x[NZ];encode(v,x);double nm=0.;
  for(int k=0;k<NZ;k++){
    double delta=0.;
    for(int h=0;h<MS;h++)delta+=d[h]*X[(b*MS+h)*NZ+k];
    nm=fmax(nm,fabs(delta));x[k]+=delta;
  }
  chart(v,x);
  double low=1.e9,lowmu=0.,sum=0.,comp=0.;
  for(int k=0;k<NC;k++){
    double mu=0.,c=0.;
    for(int h=0;h<MS;h++){
      mu+=d[h]*dual[(b*MS+h)*NC+k];
      c+=d[h]*C[(b*MS+h)*NC+k];
    }
    low=fmin(low,c);lowmu=fmin(lowmu,mu);sum+=fmax(0.,-c);comp+=fabs(c*mu);
  }
  row[5]=winner.cost;row[6]=low;row[7]=lowmu;row[8]=sum;row[9]=comp;row[10]=nm;row[11]=b;row[12]=tr;
}
// A physical chart change for the E2-to-E3 meniscus of air. At fixed d-line
// powers of E2's first face and the E3 exit and fixed E3 thickness, preserve
// the intervening ABCD matrix *and* the edge air gap at the old joint radius.
DEV double dsag(double c,double r){
  double v=sqrt(fmax(1.e-10,1.-sq(c*r)));
  return r*r/(v*(1.+v));
}
DEV bool carry(const Lens&L,double nd,double*delta,double&res){
  double r=.999954/L.a[5],n=L.n[4],m=L.n[7],c=L.a[3],e=L.a[4],u=L.a[18]/n,g=L.a[19];
  double p0=(1.-n)*c,H=g*p0,A=1.-H,B=g+A*u,K=p0+(m-1.)*e*A;
  double target=g+sag(e,r)-sag(c,r);
  if(!(p0>1.e-4&&A>.5&&H>0.&&g<.3&&r>0.))return false;
  double p=p0;
  for(int it=0;it<14;it++){
    double c3=p/(1.-nd),c4=(K-p)/(A*(m-1.));
    if(fmax(fabs(c3),fabs(c4))*r>=.99)return false;
    double f=H/p+sag(c4,r)-sag(c3,r)-target;
    double df=-H/(p*p)-dsag(c4,r)/(A*(m-1.))-dsag(c3,r)/(1.-nd);
    if(!(fabs(df)>1.e-8))return false;
    p-=fmax(-.20*p,fmin(.20*p,f/df));
    if(fabs(f)<1.e-13)break;
  }
  double newg=H/p,c3=p/(1.-nd),c4=(K-p)/(A*(m-1.)),newu=(B-newg)/A;
  res=fabs(newg+sag(c4,r)-sag(c3,r)-target);
  if(!(res<1.e-9&&newu>0&&newg>0.))return false;
  delta[3]=100.*(c3-p0/(1.-nd));delta[4]=100.*(c4-e);
  delta[16]=nd*(newu-u);delta[17]=newg-g;
  return true;
}
DEV Glass lerpmat(const Glass&g,const Glass&target,double t){
  if(t>=1.)return target;
  double x[6],y[6];coords(g,x);coords(target,y);
  for(int k=0;k<6;k++)x[k]+=t*(y[k]-x[k]);
  return raw(x);
}
// Arms 0 and 1: one-shot power transfer and full Schur predictor.
// Arms 2 and 3: equal-work spectral continuation, with or without
// a second-order correction in the equal-ABCD edge-gap chart above.
KERNEL void transport(const Lens*base,const Lens*target,Lens*state,int arm,int stage,int total,
                      double*note){
  int b=blockIdx.x;const Lens&L=base[b];const Lens&T=target[b];Lens&S=state[b];
  if(arm<2&&stage>0)return;
  double t=arm<2?1.:double(stage+1)/total,step=arm<2?1.:1./total;
  Lens ref=L;
  for(int j=0;j<NA;j++){
    int k=slot(j);
    auto a=material(L,k),z=material(T,k);
    subst(ref,k,z);
    subst(S,k,lerpmat(a,z,t));
  }
  double x[NZ],y[NZ],z[NZ];encode(S,x);encode(ref,y);encode(T,z);
  if(arm>0)for(int i=0;i<NZ;i++)x[i]+=step*(z[i]-y[i]);
  bool pass=false;double res=0.;
  if(arm==3){
    // Eliminate the first-order component of the change of charts. It is
    // already in the Schur predictor. Use the local scaled spectral coordinate.
    double b0[NZ]={},b1[NZ]={},b2[NZ]={},eps=1.e-4;
    Glass g=material(L,1),goal=material(T,1);
    pass=carry(L,S.n[4],b1,res)&&carry(L,lerpmat(g,goal,t-step).n[1],b0,res)
          &&carry(L,lerpmat(g,goal,eps).n[1],b2,res);
    if(pass)for(int i=0;i<NZ;i++)x[i]+=b1[i]-b0[i]-step*b2[i]/eps;
  }
  chart(S,x);
  note[2*b]=pass;note[2*b+1]=res;
}
// Match the literal E1, E3 and E8 optical prescriptions back to the
// catalogue; a relaxed, unmatched filter cannot become a submission.
KERNEL void filters(const Lens*L,const Glass*cat,int n,int*id){
  int b=blockIdx.x,k=blockIdx.y,s=k==0?0:k==1?2:7;
  auto a=material(L[b],s);
  int best=-1;
  double tol=1.e-11;
  for(int i=0;i<n;i++){
    double err=0.;
    for(int j=0;j<3;j++)err=fmax(err,fmax(fabs(a.n[j]-cat[i].n[j]),fabs(a.a[j]-cat[i].a[j])));
    if(err<tol){best=i;tol=err;}
  }
  id[b*3+k]=best;
}
KERNEL void accumulate(const Lens*newbest,const Quality*q,Lens*best,Quality*old){
  int b=blockIdx.x;
  if(feasible(q[b])&&(!feasible(old[b])||q[b].v<old[b].v)){
    best[b]=newbest[b];old[b]=q[b];
  }
}
KERNEL void census(const int*ok,int n,const int*failed,int b,double*out){
  int t=threadIdx.x;
  int x=0,y=0;
  for(int j=t;j<n;j+=blockDim.x)x+=ok[j];
  for(int j=t;j<b;j+=blockDim.x)y+=failed[j];
  double u=sumblock(x),v=sumblock(y);
  if(t==0){out[0]=u;out[1]=v;}
}
