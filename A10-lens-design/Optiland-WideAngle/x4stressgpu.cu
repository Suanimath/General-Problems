// First five points are chief and cardinal rays. Trace exactly fifteen
// physical folding-free faces. A non-stop clip invalidates the whole
// optical case, without masking samples or altering the pupil.
extern "C" __global__ void actual15(const double* F,const double* H,int B,int N,double* out,int* bad){
 const int j=blockIdx.x*blockDim.x+threadIdx.x;
 int count=N*N+5;
 if(j>=B*12*count)return;
 int px=j%count,f=j/count,b=f/12,m=f%3;
 double x0=0.,y0=0.;
 if(px>=5){
   x0=2.*((px-5)%N)/(N-1)-1.;
   y0=2.*((px-5)/N)/(N-1)-1.;
   if(x0*x0+y0*y0>1.)return;
 }else{y0=px==1?1.:(px==2?-1.:0.);x0=px==3?1.:(px==4?-1.:0.);}
 double ang=(f/3%4)*0.17453292519943295769;
 const double *h=H+4*b;
 double rx=h[2]*x0,ry=h[2]*y0;
 double x=rx/h[0],y=(ry-h[1]*tan(ang))/h[0];
 V start={0.,sin(ang),cos(ang)},zero={0.,0.,0.};
 for(int attempt=0;attempt<13;++attempt){
   Tangent dx={{1.,0.,0.},zero,zero},dy={{0.,1.,0.},zero,zero};
   V q={x,y,0.},v=start;
   double phase=y*start.y,loss=0.,prev=1.,alpha=0.,behind=0.;
   bool retry=false;
   unsigned int invalid=0;
   #pragma unroll 1
   for(int i=0;i<15;i++){
     const double *s=F+9*(15*b+i);
     double c=s[0],d=s[1],n=s[2+m],tau=s[5+m],ratio=prev/n;
     double rho=q.x*q.x+q.y*q.y,g=v.z-c*(v.x*q.x+v.y*q.y),sq=g*g-c*c*rho;
     double z=1.-ratio*ratio*(1.-sq);
     if(!(sq>1.e-12&&g>0.&&z>1.e-12)){atomicOr(bad+b,1);return;}
     double ca=sqrt(sq),cb=sqrt(z),L=c*rho/(g+ca);
     V P=q+v*L;
     if(i>0 && !(behind+L>0.))invalid|=2;
     if(i!=5 && !(P.x*P.x+P.y*P.y<s[8]*s[8]))invalid|=4;
     V normal={-c*P.x,-c*P.y,1.-c*P.z};
     double k=cb-ratio*ca;
     V U=v*ratio+normal*k;
     if(!(U.z>.01)){atomicOr(bad+b,8);return;}
     double dist=(d-P.z)/U.z;
     if(i<=5){
       tangent(dx,L,dist,c,ratio,k,v,U,normal,1./ca,1./cb,i,5,-1,0.);
       tangent(dy,L,dist,c,ratio,k,v,U,normal,1./ca,1./cb,i,5,-1,0.);
     }
     if(i==5){
       double ex=rx-P.x,ey=ry-P.y;
       if(ex*ex+ey*ey>4.e-25){
         double det=dx.ts.x*dy.ts.y-dx.ts.y*dy.ts.x;
         if(!(fabs(det)>1.e-12)){atomicOr(bad+b,16);return;}
         x+=(dy.ts.y*ex-dy.ts.x*ey)/det;
         y+=(dx.ts.x*ey-dx.ts.y*ex)/det;
         retry=true;break;
       }
     }
     phase+=prev*L+n*dist;
     loss+=alpha*L+tau*dist;
     prev=n;alpha=tau;behind=dist;
     q=P+U*dist;q.z=0.;v=U;
   }
   if(retry)continue;
   if(!(behind>0.))invalid|=32;
   if(invalid)atomicOr(bad+b,(int)invalid);
   double* p=out+6*j;
   p[0]=q.x;p[1]=q.y;p[2]=v.x;p[3]=v.y;p[4]=phase;p[5]=exp(-.5*loss);
   return;
 }
 atomicOr(bad+b,64);
}
