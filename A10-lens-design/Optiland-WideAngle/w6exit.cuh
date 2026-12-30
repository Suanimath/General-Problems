
// Exit pupil is a free paraxial degree of freedom at fixed f and d
// sensor height. Use that freedom in the last five powered surfaces.
// T(sensor) L(b) T(v) L(r) T(t) L(q) T(u) L(p) T(s) L(a)
struct EXChart{
   double n,m,h,s,u,t,v,r,P,A,B,D,ratio;
   double b[4],aa[4],dd[4],sol[2]; WHMap goal;
   DEV void term(double*arr,double y,double z){
       arr[0]=y;arr[1]=-y*u-z;arr[2]=-z;arr[3]=z*u;
   }
   HDEV int init(const Lens&src,Lens&l,const WHSeed&ref,double dRatio){
       n=l.n[16];m=l.n[19];h=l.n[22];
       s=l.a[27];u=l.a[28]/m;t=l.a[29];v=l.a[30]/h;
       r=(h-1.)*l.a[14];ratio=dRatio;
       double R=src.a[36]/src.a[35];
       goal=ref.map[1];
       goal.d=goal.c*R+dRatio*(goal.d-goal.c*R);
       goal.b=(goal.a*goal.d-1.)/goal.c;
       WHMap H={1.,0.,0.,1.};
       P=ref.petz;
       l.a[10]=src.a[10]*(src.n[16]-1.)/(n-1.);
       double a0=1.;
       #pragma unroll 1
       for(int i=0;i<11;i++)if(i!=5){
           double y=(i&1)?1.:dindex(l,i,1),phi=(y-a0)*l.a[i];
           if(i>=8)P-=phi/(a0*y);
           H.put(phi,l.a[i+16]/y);a0=y;
       }
       P-=r/h;
       WHMap E=goal;
       E.put(0.,-l.a[31]);
       A=E.a*H.d-E.b*H.c;B=E.b*H.a-E.a*H.b;D=E.d*H.a-E.c*H.b;
       if(!(fabs(B)>1.e-7))return 0;
       double e=1.-v*r,w=v+e*t,c=-r,d=1.-r*t;
       term(aa,e,w);term(dd,c,d);
       for(int i=0;i<4;i++){
          b[i]=s*aa[i];dd[i]*=s;
       }
       b[0]+=e*u+w-B;b[2]-=w*u;
       dd[0]+=c*u+d;dd[2]-=d*u;
       double f[4];
       for(int i=0;i<4;i++)f[i]=aa[i]/n+dd[i]/h;
       f[0]-=A/n+D/h+B*P;f[1]+=B/m;f[2]+=B/m;
       double v0=b[0]*f[2]-b[2]*f[0],v1=b[0]*f[3]+b[1]*f[2]-b[2]*f[1]-b[3]*f[0];
       double v2=b[1]*f[3]-b[3]*f[1];
       if(fabs(v2)<1.e-20){
           if(!(fabs(v1)>1.e-20))return 0;
           sol[0]=-v0/v1;return 1;
       }
       double disc=fma(-4.*v2,v0,v1*v1);
       if(!(disc>=0.))return 0;
       double s0=-.5*(v1+copysign(sqrt(disc),v1));
       sol[0]=s0/v2;
       if(!disc||!s0)return 1;
       sol[1]=v0/s0;return 2;
   }
   DEV double form(const double*w,double p,double q)const{
       return fma(q,w[2]+w[3]*p,w[0]+w[1]*p);
   }
   HDEV bool apply(Lens&l,int root,double&dp,double&er)const{
       double p=sol[root],z=b[2]+b[3]*p;
       if(!(fabs(z)>1.e-11))return false;
       double q=-(b[0]+b[1]*p)/z;
       double x=(form(aa,p,q)-A)/B,y=(form(dd,p,q)-D)/B;
       l.a[11]=x/(1.-n);l.a[12]=p/(m-1.);l.a[13]=q/(1.-m);l.a[15]=y/(1.-h);
       dp=fabs(x/n+(p+q)/m+y/h-P);
       er=walkH(l,1,nullptr).err(goal);
       return isfinite(dp+er+x+y+p+q)&&dp<1.e-10&&er<1.e-9;
   }
};
// paired amplitude indicator at a real tangential diameter
KERNEL void endScan(int offset,int N,unsigned salt,int band,const Lens*src,const Lens*target,const WHSeed*ref,
                 int*count,double*table,Lens*out,double*recovery){
   int i=offset+blockIdx.x*blockDim.x+threadIdx.x;
   if(i>=N)return;
   double*line=table+2*WHD*i;
   for(int k=0;k<2;k++)line[k*WHD]=line[k*WHD+1]=1.e40;
   Lens l=*target;
   unsigned st=1953187u*(i+1u)+5819381u*(23u+salt);
   if(!st)st=199;
   whrand(st);whrand(st);
   double d=1.;
   int cnt[WHK]={};cnt[0]=1;
   if(i){
       double a=whrand(st),b=whrand(st),c=whrand(st),f=whrand(st),g=whrand(st);
       double y=whrand(st),w=whrand(st),h=whrand(st);
       const double lo[]={1.,.94,.77,1.01,.39,.995};
       const double hi[]={1.,.995,.94,1.29,.77,1.005};
       d=lo[band]+(hi[band]-lo[band])*y;
       double span=0.;for(int k=26;k<=31;k++)span+=src->a[k];
       if(i%5==0){
          l.a[26]=2.00006+2.8*g;
          l.a[27]=.003+4.1*a;l.a[28]=2.00006+2.3*b;
          l.a[30]=2.00006+1.7*c*c;l.a[31]=12.00006+2.8*f*f*f;
          l.a[14]=-.111+.15*h;
       }else{
          double amp=(i%5==1?.05:i%5==2?.21:i%5==3?.67:1.65);
          l.a[26]=fmax(2.00006,src->a[26]+amp*1.3*(2.*g-1.));
          l.a[27]=fmax(.00031,src->a[27]+amp*2.2*(2.*a-1.));
          l.a[28]=fmax(2.00006,src->a[28]+amp*(2.*b-.8));
          l.a[30]=2.00006+amp*.73*c*c;
          l.a[31]=12.00006+amp*.87*f*f;
          l.a[14]=fmin(.045,fmax(-.113,src->a[14]+amp*.044*(2.*h-1.)));
       }
       l.a[29]=span-l.a[26]-l.a[27]-l.a[28]-l.a[30]-l.a[31];
       if(l.a[29]<.00031){atomicAdd(count,1);return;}
   }
   EXChart chart0;
   int n=chart0.init(*src,l,*ref,d);
   cnt[1]=n>0;cnt[2]=n;cnt[3]=n==2;
   double e=1.e60;
   #pragma unroll 1
   for(int k=0;k<n;k++){
       double dp,er;
       if(!chart0.apply(l,k,dp,er))continue;
       cnt[4]++;
       if(!i){
           double z=0.;for(int m=10;m<=15;m++)z=fmax(z,fabs(l.a[m]-src->a[m]));
           e=fmin(e,z);continue;
       }
       bool valid=true;
       for(int m=11;m<16;m++)if(fabs(l.a[m])>.154)valid=false;
       if(!valid)continue;
       cnt[5]++;
       double z[NZ];encode(l,z);chart(l,z);
       if(walkH(l,1,nullptr).err(chart0.goal)>1.e-8)continue;
       cnt[6]++;
       double p[8];
       if(!finiteH(l,*ref,p,cnt[7]))continue;
       cnt[8]++;
       if(p[1]<-.038||p[2]<-.62||p[3]>.084||!(p[0]<.52))continue;
       cnt[9]++;
       if(!(p[5]>.01&&p[5]<1.4&&isfinite(p[6]+p[7])))continue;
       cnt[10]++;
       double cost=sq(p[0])+sq(.65*fmin(0.,p[1]))+sq(.09*fmin(0.,p[2]))+sq(3.*fmax(0.,p[3]-.01999));
       double*x=line+k*WHD;
       x[0]=cost;x[1]=cost-.0037*(log(p[5])+.37*p[6]);
       for(int m=0;m<8;m++)x[m+2]=p[m];
       x[10]=d;x[11]=l.a[14];x[12]=l.a[15];x[13]=k;x[14]=dp;x[15]=er;x[16]=l.xp;x[17]=i;
       out[2*i+k]=l;
   }
   if(!i)*recovery=e;
   for(int j=0;j<WHK;j++)if(cnt[j])atomicAdd(count+j,cnt[j]);
}

