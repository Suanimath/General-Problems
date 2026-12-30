// Input records (radius or signed curvature, following distance, material).
// Rear vertex to sensor is the last distance; -1 identifies air.
extern "C" __global__ void xLoad(const double*a,const double*cat,int count,int slots,int stop,
                    int curvature,double radius,XLens*bank,int*bad){
   XLens&s=bank[0];
   s.rad=radius;s.count=count;s.stop=stop;s.A=1.;s.B=0.;
   for(int i=0;i<slots*3;i++)s.n[i]=cat[i];
   double A=1.,B=0.,C=0.,D=1.,n=1.;
   for(int j=0;j<count;j++){
       if(j==stop){s.A=A;s.B=B;}
       double q=a[3*j];s.c[j]=(curvature||q==0.)?q:1./q;
       s.g[j]=a[3*j+1];s.im[j]=int(a[3*j+2]);
       if(s.im[j]>=slots||s.im[j]<-1){bad[0]=1;return;}
       double m=s.index(j,1),p=s.c[j]*(m-n),t=s.g[j]/m;
       C-=p*A;D-=p*B;A+=t*C;B+=t*D;n=m;
   }
   if(n!=1.||!(s.A>0.))bad[0]=1;
}
template<int G>
__device__ __noinline__ void xRun(const XLens&s,int w,int v,int off,int nr,const double*angle,
            const double*xyw,XImage*out,double*stats,int*bad){
   int id=off+blockIdx.x*blockDim.x+threadIdx.x;
   int j=id%nr;
   const double*x=xyw+3*j;
   double*row=stats+4*id;
   int reps=0;
   if(!xDisp<G>(s,w,v,angle[id/nr]*.017453292519943295769,x[0],x[1],out+id*(G+2),row,reps))atomicAdd(bad,1);
   row[3]=reps;
}
extern "C" __global__ void xRays(const XLens*bank,int w,int v,int G,int off,int nf,int nr,
                      const double*angles,const double*xyw,XImage*out,double*stats,int*bad){
   if(off+blockIdx.x*blockDim.x+threadIdx.x>=nf*nr)return;
   if(G==2)xRun<2>(bank[0],w,v,off,nr,angles,xyw,out,stats,bad);
   if(G==6)xRun<6>(bank[0],w,v,off,nr,angles,xyw,out,stats,bad);
   if(G==8)xRun<8>(bank[0],w,v,off,nr,angles,xyw,out,stats,bad);
}
extern "C" __global__ void xNodes(int nr,int na,double off,double* xyw){
 int k=blockIdx.x*blockDim.x+threadIdx.x;
 if(k>=nr*na)return;
 constexpr double pi=3.141592653589793238462643383279502884;
 double x=cos(pi*(k/na+.75)/(nr+.5)),dp=0.;
 for(int it=0;it<18;it++){
  double a=1.,b=0.;
  for(int j=1;j<=nr;j++){
   double g=b;b=a;a=((2.*j-1.)*x*b-(j-1.)*g)/j;
  }
  dp=nr*(x*a-b)/(x*x-1.);
  double r=a/dp;x-=r;if(fabs(r)<1.e-16)break;
 }
 double h=2.*pi*(k%na+off)/na,rad=sqrt(.5*(x+1.));
 xyw[3*k]=rad*cos(h);xyw[3*k+1]=rad*sin(h);
 xyw[3*k+2]=1./((1.-x*x)*dp*dp*na);
}

template<int G>
__device__ __noinline__ void xGram(int nr,const XImage*rows,const double*xy,double*gram){
   int t=threadIdx.x,i=blockIdx.x,j=blockIdx.y,f=blockIdx.z;
   double z=0.;
   for(int r=t;r<nr;r+=blockDim.x){
       const XImage*p=rows+(f*nr+r)*(G+2)+2;
       z+=xy[3*r+2]*(p[i].x*p[j].x+p[i].y*p[j].y);
   }
   __shared__ double d[128];
   d[t]=z;__syncthreads();
   for(int k=64;k;k>>=1){if(t<k)d[t]+=d[t+k];__syncthreads();}
   if(!t)gram[(f*G+i)*G+j]=d[0];
}
extern "C" __global__ void xQuad(int G,int nr,const XImage*rows,const double*xy,double*gram){
   if(G==2)xGram<2>(nr,rows,xy,gram);
   if(G==6)xGram<6>(nr,rows,xy,gram);
   if(G==8)xGram<8>(nr,rows,xy,gram);
}
