// Exact finite-aperture accounting for two directional NA spans.
// Entrance y and x are physical coordinates in the first vertex plane.
// The derivative is per radian at fixed normalized stop coordinate.
constexpr int WFI=28;
struct WFTrace {
   double a,y,p,S,dy,dp,din;
};
__device__ __noinline__ bool wfTangent(const Lens&z,int w,double angle,double eta,
                                      WFTrace&r,int&passes){
   double si,co;sincos(PI*angle/180.,&si,&co);
   const double*H=z.a;
   double stop=H[32]*eta,iy=(stop-H[36]*(si/co))/H[35];
   for(int rep=0;rep<13;rep++){
      ++passes;
      XState l={{0.,iy,0.},{0.,si,co}},a={{0.,1.,0.},{}},b={{},{0.,co,-si}};
      bool hit=true;double n=1.,op=si*iy;
      #pragma unroll 1
      for(int j=0;j<=16;j++)if(j!=5){
         double m=j==16||j%2?1.:z.n[3*(j/2)+w];
         double c=j==16?0.:H[j],t=j==16?0.:H[16+j];
         XStep s;XSec f;XVec in=l.p;
         if(!xStep(l,c,m,t,s,false)||!f.set(in,s,s,m))return false;
         op+=n*n*s.t;n=m;
         f.step(b,c,false);
         if(j<=6)f.step(a,c,false);
         if(j==6){
            if(!(fabs(a.x.y)>1.e-10))return false;
            double err=l.x.y-stop;
            if(fabs(err)>3.e-13){iy-=err/a.x.y;hit=false;break;}
            r.din=-b.x.y/a.x.y;
            b.x=b.x+a.x*r.din;b.p=b.p+a.p*r.din;
         }
      }
      if(!hit)continue;
      r.a=iy;r.y=l.x.y;r.p=l.p.y;r.S=op;r.dy=b.x.y;r.dp=b.p.y;
      return isfinite(r.a+r.y+r.p+r.S+r.dy+r.dp+r.din);
   }
   return false;
}
__device__ __noinline__ bool wfPlain(const Lens&z,int w,double angle,double x,double y,
                     Hit&r,double*src,int&n){
    double step=1.e3;
    return shoot(z,w,angle,x,y,r,nullptr,step,n,src);
}
DEV double wfW(const Hit&q,const Hit&o){return q.s-o.s-q.v*(q.y-o.y);}
__device__ __noinline__ bool wfCalculate(const Lens&z,int w,double theta,double h,double*d,int&calls,int&its){
    double si,co;sincos(theta*PI/180.,&si,&co);
    WFTrace o,a,b;
    calls+=3;
    if(!wfTangent(z,w,theta,0.,o,its)||!wfTangent(z,w,theta,1.,a,its)
                                       ||!wfTangent(z,w,theta,-1.,b,its))return false;
    Hit s;double ent[2];
    ++calls;
    if(!wfPlain(z,w,theta,1.,0.,s,ent,its))return false;
    double r=ef/(2.*fn),Lc=a.a-b.a,Ds=-2.*s.u,Dt=b.p-a.p;
    if(!(o.dy>0.&&Dt>0.&&Ds>0.&&Lc>0.&&ent[0]>0.))return false;
    double at=Lc/(2.*r),bt=ef/(co*co*o.dy);
    double as=ent[0]/r,bs=theta?ef*(si/co)/o.y:bt;
    if(!(bs>0.))return false;
    double ti=co*Lc/o.dy,ta=Dt-ti;
    double sj=theta?2.*si*ent[0]/o.y:ti;
    double sa=theta?2.*((s.y-o.y)*s.u-s.x*s.v)/o.y:ta;
    double gw=co*Lc-Dt*o.dy-(a.y-o.y)*a.dp+(b.y-o.y)*b.dp;
    double et=-(a.y-o.y)*a.dp+(b.y-o.y)*b.dp;
    d[0]=o.y;d[1]=o.dy;d[2]=1./bs-1.;
    d[3]=theta?(co*co*o.dy/ef-1./bs)/(si*co):0.;
    d[4]=Dt;d[5]=Ds;d[6]=at;d[7]=bt;d[8]=as;d[9]=bs;
    d[10]=ti;d[11]=ta;d[12]=sj;d[13]=sa;
    d[14]=et/o.dy;d[15]=-gw/o.dy;d[16]=gw;
    d[17]=Ds-sj-sa;d[18]=Lc;d[19]=ent[0]*2.;
    d[20]=o.a;d[21]=a.a;d[22]=b.a;
    for(int j=23;j<WFI;j++)d[j]=0.;
    if(h>0.){
       double ref[3][4];
       #pragma unroll 1
       for(int t=0;t<3;t++){
          double th=theta+(t-1.)*h;
          Hit q[3];double er=0.;
          #pragma unroll 1
          for(int k=0;k<3;k++){
             ++calls;
             if(!wfPlain(z,w,th,0.,k==0?0.:k==1?1.:-1.,q[k],ent,its))return false;
             if(t==1){
                const WFTrace&u=k==0?o:k==1?a:b;
                er=fmax(er,fmax(fabs(ent[1]-u.a),fmax(fabs(u.y-q[k].y),fabs(u.S-q[k].s))));
                er=fmax(er,fabs(u.p-q[k].v));
             }
          }
          if(t==1)d[23]=er;
          ref[t][0]=q[0].y;ref[t][1]=q[1].v;ref[t][2]=q[2].v;
          ref[t][3]=wfW(q[1],q[0])-wfW(q[2],q[0]);
       }
       double r=90./(PI*h);
       d[24]=(ref[2][0]-ref[0][0])*r-o.dy;
       d[25]=(ref[2][1]-ref[0][1])*r-a.dp;
       d[26]=(ref[2][2]-ref[0][2])*r-b.dp;
       d[27]=(ref[2][3]-ref[0][3])*r-gw;
    }
    for(int j=0;j<WFI;j++)if(!isfinite(d[j]))return false;
    return true;
}
KERNEL void wfObserve(const Lens*x,int n,double h,int compact,double*out,int*bad,unsigned long long*stats){
   int i=blockDim.x*blockIdx.x+threadIdx.x;
   int k=compact?2:12;
   if(i>=k*n)return;
   int w=compact?1:i%3;
   double angle=compact?(i%2?30.:20.):10.*((i%12)/3);
   int c=0,a=0;
   bool pass=wfCalculate(x[i/k],w,angle,h,out+i*WFI,c,a);
   if(!pass)atomicAdd(bad+i/k,1);
   atomicAdd(stats,(unsigned long long)c);
   atomicAdd(stats+1,(unsigned long long)a);
   atomicAdd(stats+2,(unsigned long long)!pass);
}
DEV double wfCoordinate(const double*d,int route){
   const double*x=d+WFI;
   if(route==0)return x[6];
   if(route==1)return x[7];
   if(route==2)return x[4];
   if(route==3)return x[8];
   if(route==4)return x[7]/d[7];
   if(route==5)return x[6]/d[6];
   if(route==6)return x[6]*x[8];
   if(route==7)return x[4]*x[5];
   if(route==8)return x[7]*x[9];
   return 1.;
}
KERNEL void wfTarget(const double*base,int n,const int*route,const double*levels,int num,
                     int stages,int step,double*locks){
    int i=blockIdx.x;
    if(i>=n)return;
    int k=route[i];
    double v=wfCoordinate(base+i*2*WFI,k),rate=levels[i%num]*step/stages;
    locks[3*i]=k;locks[3*i+1]=v*(1.+rate);locks[3*i+2]=rate<0.?-1.:1.;
}
KERNEL void wfGuide(const double*obs,const int*bad,const double*target,int stride,double*c,Quality*q){
    int i=blockIdx.x;
    double*a=c+i*NC;
    const double*r=target+3*(i/stride);
    if(bad[i]){q[i].bad=1.;return;}
    int k=int(r[0]);
    if(k<0)return;
    double u=wfCoordinate(obs+i*2*WFI,k);
    a[0]=fmin(a[0],a[1]);
    a[1]=r[2]*20.*(u/r[1]-1.);
    q[i].slack=fmin(q[i].slack,a[1]);
}
