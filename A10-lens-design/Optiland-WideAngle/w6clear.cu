// Search maximum real-ray radius on every face. The stop is physical.
// Tiling in angle and field gives many independent starts, not a proof.
#define CLEAR extern "C" __global__
constexpr int CROWS=32;
struct CNode{
   double r,h,t,p;
};
D bool clearRay(const Config&l,int w,double h,double t,double p,Stats&s,int*count){
   reset(s); Probe q;
   bool ok=shoot(l,w,PI*h/180.,p*cos(t),p*sin(t),q,s);
   atomicAdd(count,1);
   if(!ok)atomicAdd(count+1,1);
   return ok;
}
CLEAR void clearGrid(const Data*d,int start,CNode*out,int*count){
    // 8 x 4 regions, overlapping. Per region 17 x 33 x 9 probes.
    int k=blockIdx.x+start, t=threadIdx.x,w=k/32,j=k%32;
    const Config&l=d->l;
    CNode best[M]={};
    for(int i=t;i<17*33*9;i+=128){
        double h=(16*(j/4)+i/(33*9))*(30./128.);
        double a=(32*(j%4)+i/9%33-64)*(PI/128.);
        double p=(i%9)/8.;
        Stats s;
        if(!clearRay(l,w,h,a,p,s,count))continue;
        for(int u=0;u<l.m;u++)if(s.height[u]>best[u].r)best[u]={s.height[u],h,a,p};
    }
    __shared__ CNode rows[128];
    for(int u=0;u<l.m;u++){
        rows[t]=best[u];
        __syncthreads();
        for(int z=64;z;z/=2){
            if(t<z&&rows[t+z].r>rows[t].r)rows[t]=rows[t+z];
            __syncthreads();
        }
        if(!t)out[(w*l.m+u)*CROWS+j]=rows[0];
        __syncthreads();
    }
}
CLEAR void clearOpt(const Data*d,int start,int N,int steps,CNode*nodes,int*count){
   int i=start+blockIdx.x*blockDim.x+threadIdx.x;
   if(i>=N)return;
   const Config&l=d->l;
   int u=i/CROWS%l.m,w=i/(CROWS*l.m);
   CNode q=nodes[i];
   double step[3]={30./128.,PI/128.,.125};
   if(u!=l.s)for(int it=0;it<steps;it++){
       CNode best=q;
       for(int k=0;k<6;k++){
           double x=step[k/2]*(k%2?1.:-1.);
           CNode p=q;
           if(k<2)p.h=fmin(30.,fmax(0.,p.h+x));
           else if(k<4)p.t=fmin(.5*PI,fmax(-.5*PI,p.t+x));
           else p.p=fmax(0.,fmin(1.,p.p+x));
           if(p.h==q.h&&p.t==q.t&&p.p==q.p)continue;
           Stats s;
           if(!clearRay(l,w,p.h,p.t,p.p,s,count))continue;
           p.r=s.height[u];if(p.r>best.r)best=p;
       }
       if(best.r<=q.r)for(int k=0;k<3;k++)step[k]*=.5;
       q=best;
   }
   nodes[i]=q;
}
CLEAR void clearFace(const Data*d,const CNode*grid,const CNode*nodes,double*out,double*check){
   const Config&l=d->l;
   if(threadIdx.x)return;
   double margin=1.e9,error=0.,maxgain=-1.e9;
   double win=-1.;
   for(int u=0;u<l.m;u++){
       CNode best={};int a=-1;
       for(int w=0;w<3;w++)for(int i=0;i<CROWS;i++){
          int j=(w*l.m+u)*CROWS+i;
          if(nodes[j].r>best.r){best=nodes[j];a=j;}
       }
       if(a<0){check[0]=-1.;return;}
       double r=l.rad[u]-best.r;
       if(u!=l.s&&r<margin){win=u;margin=r;}
       error=fmax(error,d->stats.height[u]-best.r);
       maxgain=fmax(maxgain,best.r-d->stats.height[u]);
       double*row=out+10*u;
       row[0]=u;row[1]=a/(CROWS*l.m);row[2]=best.h;row[3]=best.t*180./PI;
       row[4]=best.p;row[5]=best.r;row[6]=l.rad[u];row[7]=r;
       row[8]=best.r-grid[a].r;row[9]=best.r-d->stats.height[u];
   }
   check[0]=margin;check[1]=win;check[2]=maxgain;check[3]=error;
}
