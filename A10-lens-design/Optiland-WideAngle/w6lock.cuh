// The pre-stop group and the first two surfaces behind E4 are fixed.
// This allows all meridional and skew launch conditions to be reused.
KERNEL void wlInit(const Lens*z,const int*ids,LkRef*q,int*bad){
   if(threadIdx.x==0){
      for(int i=0;i<6;i++)q->original.c[i]=z->a[10+i];
      for(int i=0;i<5;i++)q->original.t[i]=z->a[26+i];
      for(int i=0;i<9;i++)q->original.index[i]=z->n[15+i];
      for(int i=0;i<3;i++)q->original.id[i]=ids[5+i];
      for(int w=0;w<3;w++){
          O6Matrix m;m.reset();double n=1.;
          for(int k=0;k<10;k++)if(k!=5){
              double a=k&1?1.:dindex(*z,k,w);
              m.lens((a-n)*z->a[k]);m.space(z->a[16+k]/a);n=a;
          }
          q->pre[w]=m;
      }
      q->init(z->a[31],ef/(2.*fn),.577350269189625765,14.);
   }
   int i=threadIdx.x;if(i>=12)return;
   int w=i/4,b=i%4;
   double x=b==0?.795:b==3?.958:0.,y=b==1?.934:b==2?-.934:.0,angle=b?30.:0.;
   Hit p;int rep=0;double step=1000.;
   if(!wlPrefix(*z,w,angle,x,y,p,nullptr,step,rep)){atomicAdd(bad,1);return;}
   q->ray[i]=LkRay{p.x,p.y,p.s-z->a[25],p.u,p.v,sqrt(1.-sq(p.u)-sq(p.v))};
}
KERNEL void wlCompare(const Lens*z,const LkRef*q,double*diag,int*bad){
   int i=threadIdx.x;if(i>=12)return;
   int w=i/4,b=i%4;
   double x=b==0?.795:b==3?.958:0.,y=b==1?.934:b==2?-.934:.0,angle=b?30.:0.;
   Hit p;int rep=0;double step=1000.;
   LkTrip j;j.start(*q);LkV c[6],X,Y;
   for(int k=0;k<6;k++)c[k]=j.style.c[k];
   if(!wlComplete(*z,w,angle,x,y,p,nullptr,step,rep)||!j.one(*q,i,c,X,Y)){atomicAdd(bad,1);return;}
   diag[i]=fmax(fabs(p.x-X.z),fabs(p.y-Y.z));
   if(!(diag[i]<1.e-9))atomicAdd(bad,1);
}
HDEV bool wlFill(const Lens&base,const double*cat,const LkTrip&trial,Lens&out){
   out=base;
   const O6Three&z=trial.style;
   for(int k=0;k<6;k++)out.a[10+k]=z.c[k];
   for(int k=0;k<5;k++)out.a[26+k]=z.t[k];
   out.a[25]+=trial.left;out.a[31]+=trial.right;
   for(int k=0;k<9;k++){
      out.n[15+k]=z.index[k];out.al[15+k]=cat[6*z.id[k/3]+k%3+3];
   }
   double Z[NZ];encode(out,Z);chart(out,Z);
   return fabs(out.a[15]-z.c[5])<1.e-9;
}
KERNEL void wlDraw(const Lens*start,const WHSeed*ref,const LkRef*q,const double*cat,
      const int*pool,const int*active,int n,int mode,int seed,double stretch,
      int it,double blend,int N,int off,int cap,double*rows,int*count){
   int l=blockIdx.x*blockDim.x+threadIdx.x;
   if(l>=cap)return;
   int arm=blockIdx.y,t=l+off;
   double*a=rows+LKLEN*(arm*N+t);a[0]=1.e80;
   int*f=count+arm*LKCOUNT;atomicAdd(f,1);
   LkTrip j;
   if(!lkSample(*q,6,cat,pool,active,n,mode,t,seed,start->a[25],start->a[31],stretch,j))return;
   atomicAdd(f+1,1);
   int nr=0;bool ok=lkSolve(*q,j,it,arm?blend:0.,a+4,nr);
   atomicAdd(f+2,nr);
   if(!ok)return;
   atomicAdd(f+3,1);
   Lens trial;
   if(!wlFill(*start,cat,j,trial))return;
   a[18]=walkH(trial,1,nullptr).err(ref->map[1]);
   if(!(a[18]<2.e-8))return;
   atomicAdd(f+4,1);
   double profile[5];nr=0;
   ok=finiteH(trial,*ref,profile,nr);
   atomicAdd(f+5,nr);if(!ok)return;
   atomicAdd(f+6,1);
   if(profile[1]>=0.&&profile[2]>=0.&&profile[3]<.019998)atomicAdd(f+7,1);
   if(!(profile[1]>-.071&&profile[2]>-.8&&profile[3]<.081))return;
   atomicAdd(f+8,1);
   double merit=sq(profile[0])+sq(1.25*fmin(0.,profile[1]))+
                     sq(.08*fmin(0.,profile[2]))+sq(1.7*fmax(0.,profile[3]-.019998));
   if(!(merit<10.))return;
   a[0]=merit;
   for(int i=0;i<3;i++)a[i+1]=j.style.id[i];
   for(int i=0;i<5;i++)a[i+19]=profile[i];
   a[24]=j.left;a[25]=j.right;a[26]=t;a[27]=mode;
   atomicAdd(f+9,1);
}
KERNEL void wlSave(const Lens*start,const LkRef*q,const double*cat,const int*pool,
      const int*active,int n,int mode,int seed,double stretch,int N,int count,
      const double*rows,const int*pick,Lens*out,double*record,int*bad){
   int i=threadIdx.x;if(i>=2*count)return;
   int t=pick[i],arm=i%2;
   if(t<0||t>=N){atomicAdd(bad,1);return;}
   const double*a=rows+LKLEN*(arm*N+t);
   LkTrip j;
   if(!lkSample(*q,6,cat,pool,active,n,mode,t,seed,start->a[25],start->a[31],stretch,j)
      ||!lkReplay(*q,j,a+4)||!wlFill(*start,cat,j,out[i])){atomicAdd(bad,1);return;}
   for(int m=0;m<3;m++)if(a[1+m]!=j.style.id[m])atomicAdd(bad,1);
   for(int m=0;m<LKLEN;m++)record[LKLEN*i+m]=a[m];
}
