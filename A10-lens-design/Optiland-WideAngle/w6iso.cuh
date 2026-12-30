// Align the cemented E3/E4 block, the physical stop conjugate and the
// system track. A distinct catalogue pair can have identical real n with
// different bulk extinction. The optical thicknesses then still determine
// real edge constraints, transmission, and physical stop-surface aiming.
struct WIso {
   WHMap M;
   double r,lo,hi,h,k,H,K,A,B,n,m,joint,T;
   DEV void init(const Lens&o,const Lens&v,double c,double ratio,double shift,double debt){
      M={1.,0.,0.,1.};
      n=v.n[7];m=v.n[10];joint=(m-n)*c;
      T=o.a[20]+o.a[22]-debt;
      double u=o.a[20]/o.n[7],w=o.a[22]/o.n[10];
      double p=(o.n[7]-1.)*o.a[4];
      M.put(p,u);M.put((o.n[10]-o.n[7])*o.a[6],w);M.put((1.-o.n[10])*o.a[7],0.);
      k=1.-u*p;h=-u+shift*k;H=M.a*h+M.b*k;K=M.c*h+M.d*k;
      r=ratio*w/u;
      A=(H+r*h)/K;B=r*k/K;
   }
   DEV double residual(double x)const{
       double y=A+B*x;
       double u=(T-x-y)/(n+r*m),v=r*u;
       return M.b-x*M.a-y*M.d+x*y*M.c-u-v+joint*u*v;
   }
   DEV int solve(double*x)const{
       double f=residual(0.),g=residual(1.),h0=residual(-1.);
       double a=.5*(g+h0)-f,b=.5*(g-h0);
       if(fabs(a)<1.e-14){
           if(fabs(b)<1.e-13)return 0;
           x[0]=-f/b;return 1;
       }
       double d=b*b-4.*a*f;if(!(d>=0.))return 0;
       double y=-.5*(b+copysign(sqrt(d),b));
       if(y==0.){x[0]=0.;return 1;}
       x[0]=y/a;x[1]=f/y;
       return d>0.?2:1;
   }
   DEV bool apply(const Lens&o,Lens&v,double x,double c,double&miss,double&petz){
       double y=A+B*x,uu=(T-x-y)/(n+r*m),vv=r*uu;
       double a=M.a-y*M.c,b=M.b-x*M.a-y*M.d+x*y*M.c,d=M.d-x*M.c;
       if(!(fabs(b)>1.e-7&&uu*n>1.5&&vv*m>1.5&&o.a[19]+x>-.02&&o.a[23]+y>-.02))return false;
       double u=(1.-vv*joint-a)/b,w=(1.-uu*joint-d)/b;
       v.a[4]=u/(n-1.);v.a[5]=v.a[6]=c;v.a[7]=w/(1.-m);
       v.a[19]=o.a[19]+x;v.a[20]=uu*n;v.a[22]=vv*m;v.a[23]=o.a[23]+y;
       double p=h+x*k;
       miss=fmax(fabs(p+uu*(k-u*p)),fabs(residual(x)));
       petz=u/n+w/m+joint/(n*m)
             -((o.n[7]-1.)*o.a[4]/o.n[7]+(1.-o.n[10])*o.a[7]/o.n[10]
                +(o.n[10]-o.n[7])*o.a[6]/(o.n[7]*o.n[10]));
       return true;
   }
};
HDEV double wiPetz(const Lens&v){
    double n=1.,P=0.;
    for(int j=0;j<16;j++)if(j!=5){
       double m=j%2?1.:dindex(v,j,1);
       P+=(m-n)*v.a[j]/(n*m);n=m;
    }
    return P;
}
KERNEL void wiExplore(const Lens*src,const Lens*dest,int N,int off,unsigned salt,int drift,
        double reward,int*stats,double*rows,Lens*bank,double*check){
   int id=off+blockIdx.x*blockDim.x+threadIdx.x;
   if(id>=N)return;
   double*q=rows+2*id*WHD;
   q[0]=q[1]=q[WHD]=q[WHD+1]=1.e35;
   const Lens&o=*src;
   Lens z=id?*dest:o;
   unsigned rng=(id+1)*77389103u+salt*381927169u;
   if(!rng)rng=96461;
   whrand(rng);whrand(rng);
   double scale=(id&1)?.065:(id&2)?.27:.85;
   double r=id?exp((2.*whrand(rng)-1.)*scale):1.;
   double c=o.a[6];
   if(id){
       double v=whrand(rng);
       c=id%6==0?c:id%6<=3?.17649-.078*v*v*v:-.17+.35*v;
   }
   double shift=drift&&id?(2.*whrand(rng)-1.)*(id%3==0?1.:.16):0.;
   double debt=0.;
   // Preserve all external d-line powers and reduced distances. Any track
   // difference must be repaid by the changing cemented module.
   for(int k=0;k<8;k++)if(k!=2&&k!=3){
       double n=o.n[3*k+1],m=z.n[3*k+1],t=(n-1.)/(m-1.);
       z.a[2*k]=o.a[2*k]*t;z.a[2*k+1]=o.a[2*k+1]*t;
       z.a[16+2*k]=o.a[16+2*k]*m/n;
       debt+=z.a[16+2*k]-o.a[16+2*k];
   }
   WIso f;f.init(o,z,c,r,shift,debt);
   int ns[WHK]={};ns[0]=1;
   if(!(fabs(f.K)>1.e-7&&f.T>3.)){atomicAdd(stats,1);return;}
   ns[1]=1;double ans[2];int nr=f.solve(ans);
   ns[2]=nr;ns[3]=nr==2;
   double bound=1.e33;
   #pragma unroll 1
   for(int a=0;a<nr;a++){
       Lens v=z;
       double e,price;
       if(!f.apply(o,v,ans[a],c,e,price))continue;
       double y[NZ];encode(v,y);chart(v,y);
       double ttl=0.;
       for(int j=0;j<16;j++)ttl+=v.a[16+j]-o.a[16+j];
       e=fmax(e,fmax(fabs(ttl),walkH(v,1,nullptr).err(walkH(o,1,nullptr))));
       if(!drift||!id)e=fmax(e,fabs(v.a[36]/v.a[35]-o.a[36]/o.a[35]));
       if(!id){
          for(int j=0;j<33;j++)e=fmax(e,fabs(v.a[j]-o.a[j]));
          bound=fmin(bound,e);continue;
       }
       if(!(e<1.e-7))continue;
       ns[4]++;
       if(!(fabs(v.a[4])<.175&&fabs(v.a[7])<.18&&v.a[32]>1.))continue;
       ns[5]++;
       if(v.a[20]+sag(c,4.7)-sag(v.a[4],4.7)<-.6||
          v.a[22]+sag(v.a[7],4.7)-sag(c,4.7)<-.6)continue;
       ns[6]++;
       double p[9];
       if(!pupilTest(v,p,ns[7],ns[8]))continue;
       ns[9]++;
       if(!(p[1]>-.10&&p[2]>-.7&&p[3]<.08&&p[0]<.48))continue;
       ns[10]++;
       double P=wiPetz(v)-wiPetz(o),dc=0.;
       for(int t=0;t<16;t+=2)dc+=sq(fmin(0.,v.a[16+t]-2.));
       double*row=q+WHD*a;
       row[0]=sq(p[0])+sq(.48*fmin(p[1],0.))+sq(.09*fmin(p[2],0.))+
              sq(1.6*fmax(p[3]-.019999,0.))+sq(.68*P)+.01*dc;
       row[1]=row[0]+reward*p[7];
       for(int t=0;t<9;t++)row[2+t]=p[t];
       row[11]=v.a[32]/o.a[32];row[12]=ans[a];row[13]=f.A+f.B*ans[a];row[14]=c;
       row[15]=e;row[16]=P;row[17]=v.a[36]/v.a[35]-o.a[36]/o.a[35];
       bank[2*id+a]=v;
   }
   if(!id)check[0]=bound;
   for(int h=0;h<WHK;h++)if(ns[h])atomicAdd(stats+h,ns[h]);
}
