// Draw real spectral neighbours in the same physical coordinates for both
// objectives. Broad, nonlocal draws are retained alongside the local charts.
constexpr int LKC=96,LKLEN=28,LKCOUNT=10;
static_assert(sizeof(LkRef)<=512*sizeof(double),"lk ref storage");
#define LKD __device__ __forceinline__
#define LKN __device__ __noinline__
LKD double lkUniform(unsigned&v){
  v^=v<<13;v^=v>>17;v^=v<<5;
  return (v+.5)*2.3283064365386962890625e-10;
}
LKD double lkMetric(const double*g,const double*h){
   double f=g[0]-h[0],d=g[1]-h[1],c=g[2]-h[2],a=f-c;
   return lksq(d/.083)+lksq(a/.004)+lksq((d-c-.30*a)/.00016);
}
// id grid is (surface pair, trial). One warp per candidate resolves ties
// deterministically including same-index, different absorption witnesses.
extern "C" __global__ void lkFamily(const LkRef*q,int n,const double*cat,int stride,
                                  const int*valid,int*pool){
   int k=blockIdx.y,j=blockIdx.x*4+(threadIdx.x>>5),lane=threadIdx.x&31;
   if(j>=n||j==q->original.id[k]||!valid[j])return;
   const double*g=q->original.index+3*k;
   double z=lkMetric(cat+stride*j,g);
   int rank=0;
   for(int i=lane;i<n;i+=32)if(valid[i]&&i!=q->original.id[k]){
      double m=lkMetric(cat+stride*i,g);
      rank+=int(m<z||(m==z&&i<j));
   }
   for(int a=16;a;a>>=1)rank+=__shfl_down_sync(0xffffffff,rank,a);
   if(lane==0&&rank<LKC)pool[k*LKC+rank]=j;
}
LKN bool lkSample(const LkRef&q,int stride,const double*cat,const int*pool,const int*ids,int n,
                   int mode,int id,unsigned seed,double front,double rear,double dilation,LkTrip&j){
   j.start(q);
   unsigned s=1694257229u*unsigned(id+1)^seed*109419u;
   if(!s)s=123459u;
   lkUniform(s);lkUniform(s);
   // 0: exactly one. 1: hit at least a pair. 2: preserve last, hit 0/1/both.
   // 3: both ends of the high-dispersion gap exchange roles.
   // 4: put the current final material into slot 0 or 1 as well.
   // 5: reshaping with the original materials.
   int m0[]={1,2,4},m1[]={3,5,6,7},m2[]={1,2,3};
   int mask=mode==0?m0[id%3]:mode==1?m1[id%4]:mode==2?m2[id%3]:mode==3?3:mode==4?3:0;
   int proxy=(id/19)%3;
   #pragma unroll
   for(int k=0;k<3;k++){
       double a=lkUniform(s),b=lkUniform(s),r=lkUniform(s);
       if(!(mask&(1<<k)))continue;
       int origin=(mode==3&&k<2)?1-k:k;
       int slot=a<.60?int(b*b*17.):int(b*LKC);
       int key=a>.945?ids[int(r*n)]:pool[origin*LKC+slot];
       if(mode==3&&k==proxy)key=q.original.id[origin];
       if(mode==4&&k==(id%2))key=q.original.id[2];
       if(key<0||key==q.original.id[k])return false;
       j.style.replace(k,key,cat+stride*key);
   }
   // Relative spread is set independently of the mask and trial branch.
   double scales[]={.002,.011,.043,.102,.22,.36,.64,1.};
   double spread=scales[(id/7)%8]*dilation;
   double length[7],mins[7],weight[7],sum=0.,budget=0.;
   length[0]=front;length[6]=rear;
   for(int i=0;i<5;i++)length[i+1]=q.original.t[i];
   for(int i=0;i<7;i++){
       mins[i]=i==6?fmin(rear,12.00001):(i&1?2.00001:.0001);
       if(i==6&&rear<11.)mins[i]=rear;
       mins[i]=fmin(mins[i],length[i]);
       double v=length[i]-mins[i];
       budget+=v;
       double b=lkUniform(s),c=lkUniform(s);
       weight[i]=(v+spread*((i&1)?.32:.22)*b)*exp(2.45*(2.*c-1.)*spread);
       sum+=weight[i];
   }
   if(!(budget>0.&&sum>0.))return false;
   if(id%13!=0||mode==5){
      j.left=mins[0]+weight[0]*budget/sum-front;
      j.right=mins[6]+weight[6]*budget/sum-rear;
      for(int k=0;k<5;k++)j.style.t[k]=mins[k+1]+weight[k+1]*budget/sum;
   }
   for(int i=0;i<6;i++){
      double old=q.original.index[3*(i/2)+1]-1.,now=j.style.index[3*(i/2)+1]-1.;
      double t=lkUniform(s),b=lkUniform(s);
      double p=q.original.c[i]*old+.061*spread*(2.*t-1.);
      j.style.c[i]=b<.17&&mode!=5?q.original.c[i]:p/now;
   }
   return true;
}
// Keep *different material assignments* even in the last polishing batch.
// For the fixed material arm enforce a separation in power space instead.
extern "C" __global__ void lkTop(const double*rows,int n,int keep,int fixed,int*pick,int*tot){
   __shared__ int ix[128],chosen[64];__shared__ double value[128];
   int arm=blockIdx.x,lane=threadIdx.x;
   const double*base=rows+LKLEN*arm*n;
   for(int i=0;i<keep;i++){
       int best=-1;double val=1.e70;
       for(int j=lane;j<n;j+=128){
           const double*a=base+j*LKLEN;
           double u=a[0];if(!(u<val))continue;
           int h=0;
           for(;h<i;h++){
               const double*b=base+chosen[h]*LKLEN;
               if(!fixed&&a[1]==b[1]&&a[2]==b[2]&&a[3]==b[3])break;
               if(fixed&&lksq(a[14]-b[14])+lksq(a[15]-b[15])+lksq(a[16]-b[16])<1.e-7)break;
           }
           if(h==i){val=u;best=j;}
       }
       ix[lane]=best;value[lane]=val;__syncthreads();
       for(int x=64;x;x>>=1){
           if(lane<x&&(value[lane+x]<value[lane]||
              (value[lane+x]==value[lane]&&ix[lane+x]<ix[lane]))){
               value[lane]=value[lane+x];ix[lane]=ix[lane+x];
           }
           __syncthreads();
       }
       if(ix[0]<0)break;
       if(!lane){chosen[i]=pick[2*i+arm]=ix[0];tot[arm]=i+1;}
       __syncthreads();
   }
}
#undef LKD
#undef LKN

