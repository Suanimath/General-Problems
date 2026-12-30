// The input strata are identical for the two methods; only the first
// block of iterations changes between exact rays and analytic cubic modes.
extern "C" __global__ void j6rate(int B,const double*Z,const double*G,const int*S,
    double mu,double*merit,double*detail,int*stats,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B)return;
    double p[54+NC],v[54],a[32];
    int j=i/n;
    merit[i]=1.e80;
    if(jetTrace(Z+i*9,G+i*6,nullptr,3,S[i],2.e-8,.47,p,a,v,false)<1)return;
    if(!(isfinite(a[7])&&isfinite(p[0])))return;
    int*count=stats+4*j;
    atomicAdd(count,1);
    double h=1.e10;
    for(int k=54;k<54+NC;k++)h=fmin(h,p[k]);
    double u=dot(p,p,54),z=cost(p,54,mu);
    if(!isfinite(z))return;
    atomicAdd(count+1,int(h>=0.));
    atomicAdd(count+2,int(u<.00430));
    atomicAdd(count+3,int(u<.00430&&h>=0.));
    double*w=detail+5*i;w[0]=u;w[1]=h;w[2]=a[7];w[3]=a[8];w[4]=a[21];
    merit[i]=z;
}
extern "C" __global__ void j6pick(int L,int n,int salt,const double*r,const double*data,const double*Z,
      const double*G,const int*idx,const int*slot,double*X,double*gl,int*who,int*pass,
      double*info,int*bad){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=4*L)return;
    int c=i/L,b=i%L;
    double best=1.e70;int win=-1;
    for(int k=0;k*L<n;k++){
        int h=k*L+(b+k*31+salt)%L;
        if(h>=n)continue;
        int j=c*n+h;
        if(r[j]<best){best=r[j];win=j;}
    }
    if(win<0){atomicAdd(bad,1);return;}
    for(int arm=0;arm<2;arm++){
        int h=2*L*c+b+L*arm;
        for(int k=0;k<9;k++)X[9*h+k]=Z[9*win+k];
        X[9*h+6]=10.*data[win*5+4];
        for(int k=0;k<6;k++)gl[6*h+k]=G[6*win+k];
        who[2*h]=idx[2*(win%n)];who[2*h+1]=idx[2*(win%n)+1];
        pass[h]=slot[win];
    }
    info[i*7]=win%n;info[i*7+1]=best;
    for(int k=0;k<5;k++)info[i*7+2+k]=data[5*win+k];
}
