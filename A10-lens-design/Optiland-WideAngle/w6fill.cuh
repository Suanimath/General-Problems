// Homotopy of the index *and absorption* of a temporary layer. At f=1
// the new E3 rear surface is optically invisible. f=0 is ordinary air.
// Every boundary is checked; only f=0 can produce a candidate.
constexpr int NFILL=10;
DEV double portion(int k,int n){return sq(1.-double(k)/n);}
KERNEL void fillset(int k,int n){fillIndex6=portion(k,n);}
KERNEL void fillstart(const Lens*base,Lens*out,int m){
  int b=blockIdx.x;
  const double seed[]={.113,.146,.166,.176,.094,.052};
  Lens v=base[b/m];
  v.a[5]=fmin(seed[b%m],v.a[6]);
  v.a[21]=.00061;
  v.a[22]-=.00061;
  double z[NZ];encode(v,z);chart(v,z);
  out[b]=v;
}
// For each bend trial, first preserve the combined d-line power. The
// reduced path length is moved into the neighbouring E4 thickness.
// This is a predictor only; tested on real rays before taking an SQP step.
KERNEL void fillstep(const Lens*in,int k,int n,int direct,Lens*out,double*trace){
  int b=blockIdx.x,j=threadIdx.x;
  if(j>=NFILL)return;
  Lens v=in[b];double *a=v.a;
  double l=v.n[7],r=v.n[10],m=1.+(l-1.)*fillIndex6;
  double old=1.+(l-1.)*(direct&&k>1?0.:portion(k-1,n));
  double p=(old-l)*a[5],q=(r-old)*a[6],target=p+q-a[21]/old*p*q;
  // At the first step use the real common curvature as reference.
  if(k==1)target=(r-l)*a[6];
  const double frac[]={1.,1.,.995,.98,.95,.913,.865,.8,.71,.58};
  double c=frac[j]*a[5],e=a[6],g=a[21];
  if(j>0){
    double P=(m-l)*c;
    double rad=fmin(6.7,.99991/fmax(.10,fabs(a[6])));
    for(int it=0;it<10;it++){
      if(fabs(r-m)>1.e-6)e=(target-P)/((r-m)*(1.-g*P/m));
      double required=sag(c,rad)-sag(e,rad)+.00053;
      g=fmax(a[21],fmax(.00053,required));
    }
    // Eliminate the final power error left by the gap estimate.
    if(fabs(r-m)>1.e-6)e=(target-P)/((r-m)*(1.-g*P/m));
    a[22]-=r*(g/m-a[21]/old);
    a[5]=c;a[6]=e;a[21]=g;
  }
  double z[NZ];encode(v,z);chart(v,z);
  out[b*NFILL+j]=v;
  double *u=trace+(b*NFILL+j)*6;
  u[0]=fillIndex6;u[1]=m;u[2]=a[5];u[3]=a[6];u[4]=a[21];
  u[5]=(m-l)*a[5]+(r-m)*a[6]-a[21]/m*(m-l)*(r-m)*a[5]*a[6]-target;
}
KERNEL void fillsel(const Lens*pool,const Quality*quality,const double*C,Lens*out,int*pick){
  int b=blockIdx.x;int best=-1;double cost=1.e90;
  for(int j=0;j<NFILL;j++){
    int i=b*NFILL+j;const auto&q=quality[i];
    if(q.bad||!(q.walk>0.)||!isfinite(q.v))continue;
    double e=q.v;
    for(int k=0;k<NC;k++)e+=.005*fmax(0.,-C[NC*i+k]);
    if(e<cost){cost=e;best=j;}
  }
  pick[b]=best;
  out[b]=pool[b*NFILL+(best<0?0:best)];
}
