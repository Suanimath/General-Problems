// Mirror-free chart on six spherical interfaces of the rear air-spaced triplet.
// Include o6reflow.cuh first. No optical operations on the host.
#define LKDEV __device__ __forceinline__
#define LKFN __device__ __noinline__
struct LkV {
  double z,x,y,t;
  LKDEV LkV()=default;
  LKDEV LkV(double a):z(a),x(0.),y(0.),t(0.){}
  LKDEV LkV(double a,double b,double c,double d):z(a),x(b),y(c),t(d){}
  LKDEV double g(int i) const {return i==0?x:i==1?y:t;}
};
LKDEV LkV operator+(LkV a,LkV b){return {a.z+b.z,a.x+b.x,a.y+b.y,a.t+b.t};}
LKDEV LkV operator-(LkV a,LkV b){return {a.z-b.z,a.x-b.x,a.y-b.y,a.t-b.t};}
LKDEV LkV operator*(LkV a,LkV b){
   return {a.z*b.z,a.x*b.z+a.z*b.x,a.y*b.z+a.z*b.y,a.t*b.z+a.z*b.t};
}
LKDEV LkV operator/(LkV a,LkV b){
   double v=a.z/b.z;
   return {v,(a.x-b.x*v)/b.z,(a.y-b.y*v)/b.z,(a.t-b.t*v)/b.z};
}
LKDEV LkV lkroot(LkV a){double v=sqrt(a.z);return {v,.5*a.x/v,.5*a.y/v,.5*a.t/v};}
LKDEV double lksq(double a){return a*a;}
struct LkM {
   LkV a,b,c,d;
   LKDEV void start(const O6Matrix&m){a=m.a;b=m.b;c=m.c;d=m.d;}
   LKDEV void initial(){a=d=1.;b=c=0.;}
   LKDEV void add(LkV p,double g){c=c-p*a;d=d-p*b;a=a+g*c;b=b+g*d;}
};
struct LkRay {double x,y,z,u,v,w;};
struct LkRef {
   O6Three original;
   O6Matrix pre[3],target;
   double ax,bx,petz,film,entrance,tangent,pzscale;
   LkRay ray[12]; // 4 per colour, first axial, last 3 at the common maximum field
   LKDEV void init(double distance,double rad,double field,double pscale){
       film=distance;entrance=rad;tangent=field;pzscale=pscale;
       petz=original.petz();target=original.map(1);ax=bx=0.;
       for(int w=0;w<=2;w+=2){
           O6Matrix m=original.map(w);
           m.space(film);int sign=w? -1:1;
           ax+=sign*(m.a*pre[w].a+m.b*pre[w].c);
           bx+=sign*(m.a*pre[w].b+m.b*pre[w].d);
       }
   }
};
// First and last axial gaps are measured relative to the reference.
// Surface powers x[0:3] are p1,p2,p3 in 1/mm. The other three powers
// follow from B,D,A successively. The determinant sets C if B != 0.
struct LkTrip {
   O6Three style;
   double left,right;
   LKDEV void start(const LkRef&q){style=q.original;left=right=0.;}
   LKDEV void guess(double*x)const {
      for(int k=1;k<4;k++)x[k-1]=style.c[k]*(style.index[3*(k/2)+1]-1.)*(k&1?-1.:1.);
   }
   LKDEV double error(const LkRef&q)const{
       O6Matrix m=style.map(1);m.pre(left);m.space(right);return m.error(q.target);
   }
   LKDEV double length(const LkRef&q)const{
       return fabs(style.length()+left+right-q.original.length());
   }
   LKFN bool decode(const LkRef&q,const double*x,LkV*c)const{
      O6Matrix goal=q.target;goal.pre(-left);goal.space(-right);
      double u=style.t[0]/style.index[1],v=style.t[2]/style.index[4],h=style.t[4]/style.index[7];
      LkV p[6];
      LkM m;m.initial();m.b=u;
      p[1]={x[0],1.,0.,0.};p[2]={x[1],0.,1.,0.};p[3]={x[2],0.,0.,1.};
      m.add(p[1],style.t[1]);m.add(p[2],v);m.add(p[3],style.t[3]);
      if(!(fabs(m.b.z)>.00001&&fabs(goal.b)>.00001&&h>.01))return false;
      p[4]=(m.b+h*m.d-goal.b)/(h*m.b);
      p[5]=((goal.b-m.b)/h-goal.d)/goal.b;
      p[0]=((goal.b*m.a-h)/m.b-goal.a)/goal.b;
      for(int k=0;k<6;k++){
         c[k]=p[k]/((style.index[3*(k/2)+1]-1.)*(k&1?-1.:1.));
         if(!(fabs(c[k].z)<.49))return false;
      }
      return true;
   }
   LKDEV void put(const LkV*c){for(int k=0;k<6;k++)style.c[k]=c[k].z;}
   LKFN void gaussian(const LkRef&q,const LkV*c,LkV*a)const {
       LkV P(0.),A(0.),B(0.);
       for(int k=0;k<6;k++){
          double n=style.index[3*(k/2)+1];
          P=P+((k&1?-1.:1.)*(n-1.)/n)*c[k];
       }
       for(int w=0;w<=2;w+=2){
           LkM m;m.start(q.pre[w]);m.add(0.,left);
           #pragma unroll 1
           for(int k=0;k<6;k++){
               double n=style.index[3*(k/2)+w];
               m.add(((n-1.)*(k&1?-1.:1.))*c[k],k==5?q.film+right:style.t[k]/(k&1?1.:n));
           }
           A=A+(w?-1.:1.)*m.a;B=B+(w?-1.:1.)*m.b;
       }
       a[0]=(P-q.petz)*q.pzscale;
       a[1]=(A-q.ax)*q.entrance;
       a[2]=(B-q.bx)*q.tangent;
   }
   // eikonal momentum vector: no unit normal re-normalization or small-angle step
   LKFN bool one(const LkRef&q,int index,const LkV*c,LkV&X,LkV&Y)const{
       const LkRay&r=q.ray[index];
       LkV x=r.x,y=r.y,z=r.z-left,u=r.u,v=r.v,w=r.w;
       double n=1.;
       #pragma unroll 1
       for(int k=0;k<6;k++){
           double m=(k&1)?1.:style.index[3*(k/2)+index/4];
           LkV a=c[k],b=w-a*(x*u+y*v+z*w);
           LkV h=z-.5*a*(x*x+y*y+z*z),arg=b*b+2.*a*n*n*h;
           if(!(arg.z>1.e-9))return false;
           LkV d=b.z>0.?(-2.)*h/(b+lkroot(arg)):(b-lkroot(arg))/(a*n*n);
           if(!(d.z*n>-.85&&d.z*n<140.))return false;
           x=x+u*d;y=y+v*d;z=z+w*d;
           LkV nx=(-1.)*a*x,ny=(-1.)*a*y,nz=1.-a*z;
           LkV dot=u*nx+v*ny+w*nz,det=dot*dot+(m*m-n*n);
           if(!(dot.z>0.&&det.z>1.e-9&&nz.z>0.))return false;
           LkV g=(m*m-n*n)/(dot+lkroot(det));
           u=u+g*nx;v=v+g*ny;w=w+g*nz;
           if(!(w.z>.001))return false;
           z=z-(k==5?q.film+right:style.t[k]);n=m;
       }
       X=x-z*u/w;Y=y-z*v/w;
       return z.z<0.;
   }
};


// Both arms compute the same Cauchy data, actual rays and paraxial
// response. Only the weights change. Invalid rows are discarded, never
// assigned perfect response or a soft near-zero rms.
struct LkEq {
   LkV p[3],x[12],y[12];
   double mu,gq,real;
   LKFN bool compute(const LkRef&q,LkTrip&j,const double*a,int&nr){
      LkV c[6];
      if(!j.decode(q,a,c))return false;
      j.put(c);
      j.gaussian(q,c,p);
      gq=lksq(p[0].z)+lksq(p[1].z)+lksq(p[2].z);
      LkV cy(0.);
      #pragma unroll 1
      for(int i=0;i<12;i++){
         nr++;
         if(!j.one(q,i,c,x[i],y[i]))return false;
         if(i%4)cy=cy+y[i];
      }
      cy=cy/9.;mu=cy.z;real=0.;
      #pragma unroll 1
      for(int i=0;i<12;i++){
         if(i%4)y[i]=y[i]-cy;
         real+=(lksq(x[i].z)+lksq(y[i].z))*(i%4?1./18.:1./6.);
      }
      return real>=0.&&real<100.&&gq>=0.&&gq<100.;
   }
   LKDEV double merit(double r)const{return (1.-r)*gq+r*real;}
   LKDEV void add(double*H,double weight,LkV v)const {
      for(int i=0;i<3;i++){
          for(int j=0;j<3;j++)H[4*i+j]+=weight*v.g(i)*v.g(j);
          H[4*i+3]-=weight*v.z*v.g(i);
      }
   }
   LKFN bool direction(double r,double tau,double*step)const {
      double H[12]={};
      for(int i=0;i<3;i++)add(H,1.-r,p[i]);
      #pragma unroll 1
      for(int i=0;i<12;i++){
          double s=r*(i%4?1./18.:1./6.);
          add(H,s,x[i]);add(H,s,y[i]);
      }
      double mean=(H[0]+H[5]+H[10])/3.;
      if(!(mean>1.e-15&&mean<1.e20))return false;
      for(int i=0;i<3;i++)H[i*5]+=tau*(.98*H[i*5]+.02*mean);
      for(int k=0;k<3;k++){
          double d=H[5*k];
          if(!(d>mean*1.e-14))return false;
          for(int i=k+1;i<3;i++){
              double h=H[4*i+k]/d;
              for(int j=k+1;j<4;j++)H[4*i+j]-=h*H[4*k+j];
          }
      }
      for(int i=2;i>=0;i--){
          double d=H[4*i+3];
          for(int j=i+1;j<3;j++)d-=H[4*i+j]*step[j];
          step[i]=d/H[5*i];
      }
      return true;
   }
   LKDEV LkV at(int k)const {return k<3?p[k]:k<15?x[k-3]:y[k-15];}
};
constexpr int LKDIAG=14;
LKFN bool lkSolve(const LkRef&q,LkTrip&trial,int rounds,double blend,double*diag,int&nr){
    double a[3],b[3],delta[3],tau=1.e-4,oldP=0.,oldR=0.;
    trial.guess(a);
    LkEq state;int steps=0;
    if(!state.compute(q,trial,a,nr))return false;
    oldP=state.gq;oldR=state.real;
    // For each proposal, every arm has exactly one new model evaluation
    // per step unless the initial geometry or factorization fails.
    LkTrip temp=trial;LkEq cand;
    #pragma unroll 1
    for(int k=0;k<rounds;k++){
        if(!state.direction(blend,tau,delta))return false;
        double len=sqrt(lksq(delta[0])+lksq(delta[1])+lksq(delta[2]));
        double z=len>.018?.018/len:1.;
        for(int i=0;i<3;i++)b[i]=a[i]+z*delta[i];
        if(cand.compute(q,temp,b,nr)&&cand.merit(blend)<state.merit(blend)){
            for(int i=0;i<3;i++)a[i]=b[i];
            trial=temp;state=cand;
            tau=fmax(2.e-10,.25*tau);steps++;
        }else tau=fmin(1.e4,12.*tau);
    }
    diag[0]=trial.error(q);diag[1]=trial.length(q);diag[2]=trial.style.petz()-q.petz;
    diag[3]=state.p[1].z;diag[4]=state.p[2].z;diag[5]=state.mu;
    diag[6]=oldP;diag[7]=oldR;diag[8]=state.gq;diag[9]=state.real;
    for(int j=0;j<3;j++)diag[10+j]=a[j];
    diag[13]=steps;
    return diag[0]<1.e-8&&diag[1]<1.e-8;
}
LKFN bool lkReplay(const LkRef&q,LkTrip&trial,const double*diag){
    LkV c[6];
    if(!trial.decode(q,diag+10,c))return false;
    trial.put(c);
    return trial.error(q)<1.e-8&&trial.length(q)<1.e-8;
}
// Validation is against the unchanged prescription, not another optimized one.
extern "C" __global__ void lkCheck(const LkRef*q,double*test,int*bad){
    int t=threadIdx.x;if(t>2)return;
    LkTrip orig;orig.start(*q);
    double a[3];orig.guess(a);
    int nr=0;
    LkEq base,plus,minus;
    double*w=test+10*t;
    if(!base.compute(*q,orig,a,nr)){atomicAdd(bad,1);return;}
    w[0]=orig.error(*q);w[1]=0.;
    for(int i=0;i<6;i++)w[1]=fmax(w[1],fabs(orig.style.c[i]-q->original.c[i]));
    w[2]=sqrt(base.gq);w[3]=sqrt(base.real);w[4]=base.mu;
    double h=4.e-8;
    a[t]+=h;if(!plus.compute(*q,orig,a,nr)){atomicAdd(bad,1);return;}
    a[t]-=2.*h;if(!minus.compute(*q,orig,a,nr)){atomicAdd(bad,1);return;}
    w[5]=w[6]=w[7]=0.;
    #pragma unroll 1
    for(int k=0;k<27;k++){
         double u=base.at(k).g(t),v=(plus.at(k).z-minus.at(k).z)/(2.*h);
         int f=k<3?5:6;
         w[f]=fmax(w[f],fabs(u-v)/(1.+fabs(u)));
         w[7]=fmax(w[7],fabs(u-v));
         if(!isfinite(u+v))atomicAdd(bad,1);
    }
    w[8]=nr;w[9]=base.x[t*4].z;
    if(!(w[0]<1.e-9&&w[1]<1.e-10&&w[2]<1.e-9&&w[5]<4.e-6&&w[6]<4.e-6&&nr==36))
        atomicAdd(bad,1);
}
#undef LKDEV
#undef LKFN

