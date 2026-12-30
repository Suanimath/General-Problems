// Three refracting surfaces with a common spherical pupil. New inner
// index pair, stop curvature and first thickness. Restore the entire d-line
// transfer AND the physical length including both neighboring air spaces.
#define NCDEV __device__ __noinline__
struct NCGlass {double n[3],alpha[3];};
struct NCMap{
  double a,b,c,d;
  DEV void put(double p,double g){
      c-=p*a;d-=p*b;a+=g*c;b+=g*d;
  }
  DEV double err(const NCMap&r)const{
      return fmax(fmax(fabs(a-r.a),.1*fabs(b-r.b)),fmax(10.*fabs(c-r.c),fabs(d-r.d)));
  }
};
DEV NCMap ncmap(const Lens&x,int w,bool outside){
   NCMap M={1.,0.,0.,1.};double n=x.n[6+w],m=x.n[9+w];
   if(outside)M.put(0.,x.a[19]);
   M.put((n-1.)*x.a[4],x.a[20]/n);
   M.put((m-n)*x.a[5],x.a[22]/m);
   M.put((1.-m)*x.a[7],outside?x.a[23]:0.);
   return M;
}
DEV double ncpoint(int i,int p){
   double x=0.,s=1.;
   while(i){s/=p;x+=s*(i%p);i/=p;}
   return x;
}
NCDEV bool ncinvert(const Lens&base,Lens&y,double delta,double t,double c,double&err){
    auto r=ncmap(base,1,false);
    double n=y.n[7],m=y.n[10],p=c*(m-n),u=t/n;
    double D=r.d-delta*r.c,Q=1.-p*u;
    double a=(r.b-r.a*delta-u)/Q;
    double tau=(base.a[20]+base.a[22]-t-delta-m*a)/(1.-m*D/Q);
    double g=base.a[19]+delta,h=base.a[23]+tau,v=a-D*tau/Q;
    if(!(g>=.0001&&h>=.0001&&t>=2.&&m*v>=2.))return false;
    double A=r.a-tau*r.c,B=r.b-delta*r.a-tau*D;
    y.a[4]=(1.-v*p-A)/B/(n-1.);
    y.a[5]=y.a[6]=c;y.a[7]=(Q-D)/B/(1.-m);
    y.a[19]=g;y.a[20]=t;y.a[21]=0.;y.a[22]=v*m;y.a[23]=h;
    if(!(fabs(y.a[4])<.24&&fabs(y.a[7])<.24))return false;
    double x[NZ];encode(y,x);chart(y,x);
    err=fmax(ncmap(y,1,true).err(ncmap(base,1,true)),fabs(delta+tau+t+v*m-base.a[20]-base.a[22]));
    return err<1.e-8&&y.a[32]>.5&&fabs(y.a[32]*c)<.999;
}
KERNEL void ncseed(const Lens*src,const NCGlass*cat,const int*pair,int sense,int begin,
            Lens*bank,int*ok,double*features){
    int i=blockIdx.x,task=i+begin;
    if(threadIdx.x)return;
    Lens z=*src;
    for(int j=0;j<2;j++)for(int l=0;l<3;l++){
       z.n[6+j*3+l]=cat[pair[j]].n[l];
       z.al[6+j*3+l]=cat[pair[j]].alpha[l];
    }
    double d=-src->a[19]+.00031+(src->a[19]+2.6)*ncpoint(task,2);
    double t=2.00007+8.*ncpoint(task,3);
    double p=ncpoint(task,5);
    double c=sense*(.002+.194*(1.-p*p));
    // The unmodified arrangement is a reproduction control, not a new idea.
    if(!task){d=0.;t=src->a[20];c=sense*fabs(src->a[5]);}
    double e=0.;
    bool good=ncinvert(*src,z,d,t,c,e);
    ok[i]=good;
    bank[i]=good?z:*src;
    double*x=features+10*i;
    x[0]=e;x[1]=d;x[2]=z.a[23]-src->a[23];x[3]=t;x[4]=c;
    x[5]=z.a[22];x[6]=z.a[32];x[7]=z.a[4];x[8]=z.a[7];x[9]=task;
}
KERNEL void ncrank(const int*ok,const Quality*q,const double*con,int n,int off,double*cost,
                 int*counter){
    int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
    int k=off+i;cost[k]=1.e90;atomicAdd(counter,1);
    if(!ok[k])return;
    atomicAdd(counter+1,1);
    if(q[i].bad||!isfinite(q[i].v))return;
    atomicAdd(counter+2,1);
    if(q[i].slack>=-1.e-8)atomicAdd(counter+3,1);
    double penalty=0.;
    for(int h=0;h<NC;h++){
       double a=con[i*NC+h];
       penalty+=sq(fmin(0.,a))*(h<31?6.:.2);
    }
    if(q[i].slack>=-.5)atomicAdd(counter+4,1);
    cost[k]=q[i].v+.1*penalty;
}
KERNEL void ncpick(int n,const Lens*pool,const double*f,const double*cost,
                    Lens*out,double*info,int*ids){
    int t=threadIdx.x,k=blockIdx.x;
    double z=1.e80;int id=-1;
    // Rotate each block of picks. A fixed index modulo four would
    // also fix the two leading base-2 digits of the first air gap.
    for(int u=t;u*gridDim.x<n;u+=blockDim.x){
        int j=u*gridDim.x+(k+37*u+u/7)%gridDim.x;
        if(j<n&&cost[j]<z){z=cost[j];id=j;}
    }
    __shared__ double tmp[128];__shared__ int idx[128];
    tmp[t]=z;idx[t]=id;__syncthreads();
    for(int s=64;s;s/=2){
       if(t<s&&tmp[t+s]<tmp[t]){tmp[t]=tmp[t+s];idx[t]=idx[t+s];}
       __syncthreads();
    }
    if(!t){
       ids[k]=idx[0];
       if(idx[0]<0)return;
       out[k]=pool[idx[0]];
       for(int l=0;l<10;l++)info[k*11+l]=f[10*idx[0]+l];
       info[k*11+10]=tmp[0];
    }
}
