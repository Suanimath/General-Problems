// Batched physical MTF residuals for two groups of thick elements.
#ifndef STOP_GAP_INDEX
#define STOP_GAP_INDEX 7
#endif
// Keep the parent catalogue, common sensor, full pupil and signed chief shift.
// Every row is a separate physical lens (a perturbation or an accepted step).
#define TAU 6.283185307179586476925
D double waveL(int m){return m==0?.0004861327:(m==1?.0005875618:.0006562725);}
D bool aim4(const double *s,const double *ext,int m,double deg,double px,double py,double *o,double *rim){
 const double ang=deg*(TAU/360.);
 V start={0.,sin(ang),cos(ang)},zero={0.,0.,0.};
 double rx=s[56]*px,ry=s[56]*py,x=rx/s[59],y=(ry-s[60]*tan(ang))/s[59];
 for(int iteration=0;iteration<9;iteration++){
  Tangent dx={{1.,0.,0.},zero,zero},dy={{0.,1.,0.},zero,zero};
  V q={x,y,0.},v=start;
  double phase=y*start.y,absorption=0.;
  bool repeat=false;
  #pragma unroll 1
  for(int i=0;i<16;i++){
   double c=s[i],d=s[16+i],n=s[32+3*(i/2)+m],t=i%2?n:1./n;
   double h=q.x*q.x+q.y*q.y,b=v.z-c*(v.x*q.x+v.y*q.y),sq=b*b-c*c*h;
   double s2=1.-t*t*(1.-sq);
   if(!(sq>1.e-7&&b>0.&&s2>1.e-7))return false;
   double ca=sqrt(sq),cb=sqrt(s2),L=c*h/(b+ca);
   V p=q+v*L,normal={-c*p.x,-c*p.y,1.-c*p.z};
   double k=cb-t*ca;
   V u=v*t+normal*k;
   if(!(u.z>.045))return false;
   if(rim)rim[i]=p.x*p.x+p.y*p.y;
   double dist=(d-p.z)/u.z,past=(1.-s[57])*d/u.z;
   if(i<=STOP_GAP_INDEX){
    tangent(dx,L,dist,c,t,k,v,u,normal,1./ca,1./cb,i,-1,STOP_GAP_INDEX,past);
    tangent(dy,L,dist,c,t,k,v,u,normal,1./ca,1./cb,i,-1,STOP_GAP_INDEX,past);
   }
   phase+=i%2?n*L+dist:L+n*dist;
   absorption+=ext[3*(i/2)+m]*(i%2?L:dist);
   q=p+u*dist;q.z=0.;v=u;
   if(i==STOP_GAP_INDEX){
    V t0=q-u*past;
    double ex=rx-t0.x,ey=ry-t0.y;
    if(ex*ex+ey*ey>2.e-25){
     double inv=1./(dx.ts.x*dy.ts.y-dx.ts.y*dy.ts.x);
     x+=(dy.ts.y*ex-dy.ts.x*ey)*inv;
     y+=(dx.ts.x*ey-dx.ts.y*ex)*inv;
     repeat=true;break;
    }
   }
  }
  if(repeat)continue;
  o[0]=q.x;o[1]=q.y;o[2]=v.x;o[3]=v.y;o[4]=phase;o[5]=exp(-.5*absorption);
  return true;
 }
 return false;
}

D double capSag(double c,double y){
 return c*y*y/(1.+sqrt(fmax(1.e-7,1.-c*c*y*y)));
}

extern "C" __global__ void analyze_sector(const double* S,const double* alpha,const double* disk,
 const double *limits,double EFL,int variations,double *base,double *bounds,int *bad){
 // disk is 3x4 polar Gauss. First 60 threads probe chiefs and rim.
 int t=threadIdx.x,b=blockIdx.x;
 __shared__ double heights[60*16],h[12*17*6],aberration[52];
 const double* s=S+61*b;
 const double* ext=alpha+(b/variations)*24;
 double *G=bounds+52*b;
 if(t<204){
  int f=t%12,k=t/12;
  double x=k<5?(k==3?1.:(k==4?-1.:0.)):disk[3*(k-5)];
  double y=k<5?(k==1?1.:(k==2?-1.:0.)):disk[3*(k-5)+1];
  bool good=aim4(s,ext,f%3,(f/3)*10.,x,y,h+t*6,t<60?heights+16*t:nullptr);
  if(!good)bad[b]=1;
 }else{
  int j=t-204;
  double theta=(j+1)*30./52.,z[6];
  bool good=aim4(s,ext,1,theta,0.,0.,z,nullptr);
  if(!good)bad[b]=1;
  aberration[j]=fabs(z[1]/(EFL*tan(theta*TAU/360.))-1.);
 }
 __syncthreads();
 __shared__ double R[16];
 if(t<12){
  double *buf=base+10*(12*b+t);
  for(int j=0;j<6;j++)buf[j]=h[6*t+j];
  buf[6]=h[6*(24+t)+3]-h[6*(12+t)+3];
  buf[7]=h[6*(48+t)+2]-h[6*(36+t)+2];
  double energy=0.;
  for(int k=0;k<12;k++){
   double a=h[6*((5+k)*12+t)+5];
   energy+=a*a*disk[3*k+2];
  }
  buf[8]=energy;
  double X=0.,V=1.;
  for(int j=STOP_GAP_INDEX;j<16;j++){
   double n=s[33+3*(j/2)];
   if(j!=STOP_GAP_INDEX)V-=s[j]*(n-1.)*(j%2?-1.:1.)*X;
   X+=s[16+j]*(j==STOP_GAP_INDEX?1.-s[57]:1.)*V/(j%2?1.:n);
  }
  buf[9]=hypot(X/V,buf[1]);
  if(!(buf[6]>.05 && buf[7]>.05 && energy>1.e-12))bad[b]=1;
 }
 if(t<8){
  double mx=0.;
  for(int k=0;k<60;k++)mx=fmax(mx,fmax(heights[16*k+2*t],heights[16*k+2*t+1]));
  R[2*t]=R[2*t+1]=sqrt(mx)*1.00135+.00015;
 }
 __syncthreads();
 if(t<16){
  double gap=limits[0],safe=limits[1],cap=limits[4];
  G[t]=(t==15?12.+safe:(t%2?gap:2.+safe))-s[16+t];
  if(t<15){
   double y=fmin(R[t],R[t+1]);
   G[16+t]=(t%2?gap:1.+safe)-s[16+t]+capSag(s[t],y)-capSag(s[t+1],y);
  }
  G[31+t]=fabs(s[t])*R[t]-cap;
  if(!(fabs(s[t])*R[t]<.999995))bad[b]=1;
 }
 if(t==0){
  double ttl=0.,p=0.;
  for(int j=0;j<16;j++)ttl+=s[16+j];
  for(int j=0;j<52;j++)p=fmax(p,aberration[j]);
  for(int j=1;j<=3;j++)p=fmax(p,fabs(h[6*(3*j+1)+1]/(EFL*tan(j*TAU/36.))-1.));
  G[47]=ttl-80.+2.*limits[1];
  const int g=STOP_GAP_INDEX;
  G[48]=limits[2]+fmax(0.,capSag(s[g],s[56]))-s[16+g]*s[57];
  G[49]=fmax(limits[5],limits[2]-capSag(s[g+1],s[56]))-s[16+g]*(1.-s[57]);
  G[50]=100.*(p-limits[3]);
  G[51]=fabs(s[57]-.5)-.4998;
 }
}

D double sphere(const double *o,const double *chief){
 double dx=o[0]-chief[0],dy=o[1]-chief[1],h=dx*o[2]+dy*o[3],R=chief[9];
 double z=(dx*dx+dy*dy-h*h)/R;
 return o[4]-chief[4]-h+z/(1.+sqrt(1.-z/R));
}

extern "C" __global__ void optical_sector(const double *S,const double *alpha,const double *base,
 const double *nodes,int n,int variations,double* output,int* bad){
 int b=blockIdx.x/8,j=blockIdx.x%8,d=j%2,f=j/2,t=threadIdx.x;
 int band=t/n;
 const double *s=S+61*b,*ext=alpha+24*(b/variations);
 __shared__ double wsum[256],real[256],imag[256];
 double amp=0.,phi=0.;
 if(band<3 && !bad[b]){
  const double *c=base+10*(b*12+3*f+band),*p=nodes+4*(t%n);
  double shift=20.*waveL(band)/c[6+d];
  double a=acos(shift),u=sin(a*p[0]);
  double x=(cos(a*p[0])-shift)*p[3],y=u*(d?p[1]:(1.+p[1])*.5);
  double L[6],R[6];
  bool one=aim4(s,ext,band,10.*f,d?x-shift:y,d?y:x-shift,L,nullptr);
  bool two=aim4(s,ext,band,10.*f,d?x+shift:y,d?y:x+shift,R,nullptr);
  if(one&&two){
   double lateral=d?0.:c[1]-base[10*(b*12+3*f+1)+1];
   phi=TAU*((sphere(L,c)-sphere(R,c))/waveL(band)-20.*lateral);
   amp=(2./(3.*3.14159265358979323846))*u*u*a*p[2]*L[5]*R[5]/c[8];
  }else bad[b]=1;
 }
 wsum[t]=amp;real[t]=amp*cos(phi);imag[t]=amp*sin(phi);
 __syncthreads();
 for(int q=blockDim.x/2;q;q>>=1){
  if(t<q){wsum[t]+=wsum[t+q];real[t]+=real[t+q];imag[t]+=imag[t+q];}
  __syncthreads();
 }
 double* out=output+blockIdx.x*(3*n+1);
 double area=1.-wsum[0],low=1.-hypot(real[0],imag[0]);
 if(!t)out[0]=area;
 if(t<3*n){
  double angle=atan2(imag[0],real[0]);
  out[1+t]=sqrt(fmax(0.,2.*amp*(low+area)))*sin(.5*(phi-angle));
 }
}
