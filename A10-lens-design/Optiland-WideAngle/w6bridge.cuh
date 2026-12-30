// Progress is affine in the six glass coordinates, not in the glass number.
// Use a separate rate per material path, with rejection against the actual
// field rays. Keep path length, step size, last accepted, memory and counters.
struct BMode{
    double progress,speed,prior,success,reject,stall,heat,frac,ref;
    double error[NZ];
};
KERNEL void prepareBridge(BMode*m,const Quality*q,double speed,double*f,double growth){
    int b=threadIdx.x;BMode&u=m[b];
    if(speed>0.){double p=u.progress;u={};u.progress=p;u.speed=speed;}
    u.ref=q[b].v;
    u.frac=u.progress>=1.||u.stall?0.:fmin(1.,u.speed/(1.-u.progress));
    f[b]=u.frac;
    f[b+blockDim.x]=growth>0.?growth*u.frac*(1.-u.progress):1.;
}
KERNEL void curveBridge(const BMode*m,const Lens*x,Lens*y){
   int b=threadIdx.x;
   BMode u=m[b];Lens v=x[b];
   double q[NZ];encode(v,q);
   double inc=(1.-u.progress)*u.frac;
   double a=u.prior>0.?fmin(2.5,sq(inc/u.prior)):0.;
   for(int i=0;i<NZ;i++)q[i]+=a*u.error[i];
   chart(v,q);y[b]=v;
}
KERNEL void chooseBridge(const Quality*a,const Quality*b,const Lens*src,Lens*dst,int bend,double*why){
   int i=threadIdx.x;
   auto cost=[](const Quality&q){return q.bad?1.e35:q.v+.7*fmax(0.,-q.slack);};
   bool yes=bend&&cost(b[i])<cost(a[i]);
   if(yes)dst[i]=src[i];
   why[i]=yes;
}
KERNEL void takeBridge(BMode*mode,const Lens*raw,Lens*s,const Lens*v,
               const Quality*q,const Quality*pred,double maxstep,double ceiling,double tol,
               double*story,int*alive){
   int i=threadIdx.x;auto&m=mode[i];auto&y=q[i];
   auto&pr=pred[i];double h=(1.-m.progress)*m.frac,p=m.progress;
   double ratio=pr.bad?1.e6:pr.v/fmax(m.ref,1.e-10);
   double r=y.v/fmax(m.ref,1.e-10);
   bool take=!y.bad&&isfinite(y.v+y.slack)&&y.v<=ceiling&&r<1.35&&y.slack>=-tol;
   if(m.frac>0.){
      if(take){
         double a[NZ],b[NZ];
         encode(raw[i],a);encode(v[i],b);
         for(int j=0;j<NZ;j++)m.error[j]=b[j]-a[j];
         m.prior=h;m.progress=m.frac>=1.?1.:p+h;
         m.success+=1.;m.heat=0.;
         double scale=(ratio<1.12&&y.slack>=-tol*.1)?1.35:(ratio>3.&&h>.0003?.78:1.08);
         m.speed=fmin(maxstep,h*scale);s[i]=v[i];
      }else{
         m.reject++;m.heat++;
         m.speed=.52*h;
         if(m.speed<2.e-5||m.heat>=9.)m.stall=1.;
      }
   }
   if(!m.stall&&m.progress<1.)atomicAdd(alive,1);
   double*z=story+16*i;
   z[0]=p;z[1]=m.progress;z[2]=h;z[3]=m.frac;z[4]=m.speed;z[5]=take;z[6]=m.success;
   z[7]=m.reject;z[8]=m.stall;z[9]=m.ref;z[10]=pr.v;z[11]=pr.slack;z[12]=pr.bad;
   z[13]=y.v;z[14]=y.slack;z[15]=y.bad;
}
KERNEL void reportBridge(const BMode*m,const Lens*v,const Glass*cat,const int*lock,double*table){
    int i=threadIdx.x;
    double w=0.,a=0.;
    for(int j=0;j<NA;j++)if(lock[i*NA+j]>=0){
       Glass g=cat[lock[i*NA+j]],r=material(v[i],slot(j));
       for(int k=0;k<3;k++){
          w=fmax(w,fabs(g.n[k]-r.n[k]));a=fmax(a,fabs(g.a[k]-r.a[k]));
       }
    }
    table[i*4]=m[i].progress;table[i*4+1]=m[i].stall;table[i*4+2]=w;table[i*4+3]=a;
}

