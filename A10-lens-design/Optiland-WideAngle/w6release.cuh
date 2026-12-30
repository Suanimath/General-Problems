// Full-score units. At fixed d, minimize the local quadratic (plus
// nonnegative contact-opening regularization) over every linearized wall.
constexpr int WKD=18;
DEV double wkDot(const double*a,const double*b){
   double v=0.;
   #pragma unroll 1
   for(int i=0;i<WAM;i++)v=fma(a[i],b[i],v);
   return v;
}
KERNEL void wkPrepare(const Lens*base,const Glass*cat,const double*info,
    const double*H,const double*A,const double*C,const double*grad,
    double*move,double*normals,double*G,double*con,int*fail){
    int b=blockIdx.x,t=threadIdx.x;
    const double*k=info+WAD*b;
    __shared__ double d[WAM];
    if(t<WAM)d[t]=0.;
    __syncthreads();
    if(t<2&&k[t]>=0.&&k[0]>=0.){
       int j=int(k[t]);double r[6];coords(material(*base,j),r);
       coords(cat[int(k[2+t])],d+6*j);
       for(int i=0;i<6;i++)d[6*j+i]-=r[i];
    }
    __syncthreads();
    if(!t)fail[b]=k[0]<0.;
    if(t<WAM)move[b*WAM+t]=d[t];
    if(t<NC){
       con[b*NS*NC+t]=C[t]+wkDot(A+t*WPN+NZ,d);
       for(int i=0;i<NZ;i++)G[(b*NC+t)*NZ+i]=A[t*WPN+i];
    }
    for(int j=t;j<NZ*NZ;j+=blockDim.x)normals[NH*b+j]=H[WPN*(j/NZ)+j%NZ];
    if(t<NZ)normals[NH*b+NZ*NZ+t]=-grad[t]-wkDot(H+t*WPN+NZ,d);
}
KERNEL void wkCheck(const Lens*base,const Glass*cat,const double*info,const double*H,
       const double*grad,const double*move,const double*G,const double*con,
       const double*normals,const Step*steps,const double*mu,double floor,
       double*out,Lens*z,double*mult){
    int b=blockIdx.x,t=threadIdx.x;
    const Step&u=steps[NUMD*b];
    const double*k=info+WAD*b,*d=move+b*WAM;
    const double*c=con+b*NS*NC;
    const double*R=normals+b*NH;
    const double*g=G+b*NC*NZ;
    if(k[0]<0.){
       if(!t)z[b]=*base;
       return;
    }
    __shared__ double delta[WPN],linear[WPN],second[WPN],station[NZ],marg[NC],elect[NC];
    if(t<WPN)delta[t]=t<NZ?u.d[t]:d[t-NZ];
    if(t<NC){
        double v=c[t]+dot29(g+t*NZ,u.d);
        marg[t]=v;elect[t]=u.mu[t];
        mult[b*NC+t]=u.mu[t];
    }
    __syncthreads();
    if(t<WPN){
       double hx=dot29(H+t*WPN,delta)+wkDot(H+t*WPN+NZ,d);
       second[t]=.5*delta[t]*hx;
       linear[t]=grad[t]*delta[t];
       if(t<NZ){
          double e=hx+grad[t];
          for(int i=0;i<NC;i++)e-=g[i*NZ+t]*u.mu[i];
          station[t]=fabs(e);
       }
    }
    __syncthreads();
    if(t)return;
    double*r=out+b*WKD;
    double l=0.,q=0.,minS=1.e20,minM=1.e20,cpl=0.,full=0.,opened=0.,norm=0.;
    int add=0,remove=0;
    for(int i=0;i<WPN;i++){l+=linear[i];q+=second[i];}
    for(int i=0;i<NC;i++){
       double w=elect[i],a=marg[i];
       minS=fmin(minS,a);minM=fmin(minM,w);cpl+=fabs(a*w);
       if(mu[i]>floor&&w<=floor)remove++;
       if(mu[i]<=floor&&w>floor)add++;
       if(mu[i]>floor)opened=fmax(opened,fabs(a));
    }
    double reg=0.;
    for(int i=0;i<NZ;i++){
       full+=station[i];norm+=sq(u.d[i]);
       double w=.5*dot29(R+NZ*i,u.d)-R[NZ*NZ+i];
       reg+=u.d[i]*w;
    }
    r[0]=l;r[1]=q;r[2]=l+q;r[3]=minS;r[4]=minM;r[5]=cpl;
    r[6]=u.stationarity;r[7]=full;r[8]=u.mag;r[9]=sqrt(norm);r[10]=opened;
    r[11]=add;r[12]=remove;r[13]=u.nactive;r[14]=u.niter;r[15]=u.primal;r[16]=reg;
    bool pass=(minS>=-1.e-6&&minM>=-1.e-12&&cpl<2.e-7&&u.stationarity<2.e-6&&
         u.primal<5.e-6&&isfinite(l+q+u.mag+reg+full));
    r[17]=pass;
    Lens v=*base;
    for(int t=0;t<2;t++)if(k[t]>=0.)subst(v,int(k[t]),cat[int(k[2+t])]);
    double coord[NZ];encode(v,coord);
    for(int i=0;i<NZ;i++)coord[i]+=u.d[i];
    chart(v,coord);z[b]=v;
}
// Minimum-change nonlinear wall correction. The two arms share A, the
// linear algebra, step cap and pilot checks. Only the contact indices vary.
KERNEL void wkQr(const double*A,const double*c,const double*mult,double eps,
       const double*info,const Quality*stat,Lens*x,int fixed){
    int b=blockIdx.x,i=threadIdx.x;
    if(info[b*WAD]<0.||stat[b].bad)return;
    const double*m=mult+(fixed?0:b*NC);
    __shared__ double basis[NZ][NZ],diff[NZ],a[NZ];
    double d=0.;int n=0;
    for(int wall=0;wall<NC&&n<NZ;wall++){
       if(m[wall]<=eps)continue;
       double t=i<NZ?A[wall*WPN+i]:0.,p=t*t,r=t*d;
       for(int k=16;k;k>>=1){
           p+=__shfl_xor_sync(0xffffffff,p,k);
           r+=__shfl_xor_sync(0xffffffff,r,k);
       }
       // Reorthogonalize to tolerate nearly parallel aperture constraints.
       for(int rep=0;rep<2;rep++)for(int j=0;j<n;j++){
           double q=i<NZ?basis[j][i]:0.,v=q*t;
           for(int k=16;k;k>>=1)v+=__shfl_xor_sync(0xffffffff,v,k);
           t-=q*v;
       }
       double s=t*t;
       for(int k=16;k;k>>=1)s+=__shfl_xor_sync(0xffffffff,s,k);
       if(!(s>1.e-19*fmax(p,1.e-30)))continue;
       if(i<NZ)basis[n][i]=t*rsqrt(s);
       d-=t*(c[NC*b+wall]+r)/s;
       n++;__syncwarp();
    }
    if(i<NZ)diff[i]=d;
    __syncwarp();
    if(i==0){
       double scale=0.;encode(x[b],a);
       for(int j=0;j<NZ;j++)scale=fmax(scale,fabs(diff[j]));
       scale=fmin(1.,.35/fmax(1.e-11,scale));
       for(int j=0;j<NZ;j++)a[j]+=scale*diff[j];
       chart(x[b],a);
    }
}
KERNEL void wkMark(int n,const double*diag,const double*info,const Quality*q,
      double*rank,int*stats,int fixed){
   int t=blockIdx.x*blockDim.x+threadIdx.x;
   if(t>=n||info[t*WAD]<0.)return;
   const double*r=diag+t*WKD;
   atomicAdd(stats,1);
   if(r[17])atomicAdd(stats+1,1);
   if(r[11])atomicAdd(stats+2,1);
   if(r[12])atomicAdd(stats+3,1);
   if(!r[17]&&!fixed){
      for(int j=0;j<4;j++)rank[j*n+t]=1.e70;
      return;
   }
   bool sw=r[11]||r[12];
   if(r[17]&&sw)atomicAdd(stats+4,1);
   if(q[t].bad||rank[t]>1.e40)return;
   if(sw)atomicAdd(stats+5,1);
   if(sw&&q[t].slack>=-1.e-7)atomicAdd(stats+6,1);
   rank[n+t]=fixed?info[t*WAD+6]:r[2];
   rank[2*n+t]=sw?rank[t]:1.e60;
   rank[3*n+t]=sw?rank[n+t]:1.e60;
}
