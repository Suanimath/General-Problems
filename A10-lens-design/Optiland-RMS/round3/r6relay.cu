// Extending the d-focal chart to arbitrary adjacent elements.
// Normalized ray coordinates (y/f,n*theta); all spaces to the right of a
// selected pair are collapsed to one virtual propagation at d, not at F,C.
struct FM {
 double a,b,c,d;
 D void reset(){a=d=1.;b=c=0.;}
 D void space(double g){a+=g*c;b+=g*d;}
 D void power(double p){c-=p*a;d-=p*b;}
 D void lens(const double *s,int w,int lo,int hi) {
  reset();
  for(int i=lo;i<=hi;++i){
   double n=s[24+3*(i/2)+w];
   power(s[i]*FREF*(n-1.)*((i%2)?-1.:1.));
   if(i!=hi)space(s[12+i]/(FREF*((i%2)?1.:n)));
  }
 }
};
// q k: alpha[3], beta[3], fixed tail offset, d BFL, original V,
//      A_suffix[3], B_suffix[3], full target A,B (each 3)
extern "C" __global__ void rfStart(const double*s,double*q,double*rays,int*bad){
 int k=threadIdx.x;
 if(k<5){
  double*p=q+24*k;
  int j=2*k;
  FM m,t;m.lens(s,1,0,11);p[7]=m.a;
  t.lens(s,1,j+4,11);t.space(p[7]);
  p[6]=k==4?0.:t.b/t.a;
  p[8]=k==4?p[7]:s[15+j]/FREF+p[6];
  for(int w=0;w<3;++w){
   m.lens(s,w,j,j+3);
   m.space(p[8]);p[w]=m.a;p[3+w]=m.b;
   t.lens(s,w,j+4,11);t.space(p[7]);
   p[9+w]=t.a;p[12+w]=t.b;
   m.lens(s,w,0,11);m.space(p[7]);
   p[15+w]=m.a;p[18+w]=m.b;
  }
  p[21]=s[j]*FREF;p[22]=s[12+j]/FREF;p[23]=s[13+j]/FREF;
 }
 // Probe two actual field cones; use the anchor launch coordinates for
 // fast ranking, and let the downstream real-ray stage re-aim exactly.
 if(k<24){
  int w=k/8,h=k%8;
  double radius[8]={.43,.91,.21,.76,.76,.93,.93,.93};
  double y[8]={0.,0.,0.,.69,-.69,.9,-.9,0.};
  double a=sqrt(radius[h]*radius[h]-y[h]*y[h])*s[54],b=y[h]*s[54];
  double theta=h>=2?14.*PI/180.:0.;
  double x=a/s[55],z=(b-s[56]*tan(theta))/s[55];
  V inc={0.,sin(theta),cos(theta)},p,u,v;
  Hit hit;
  for(int it=0;it<10;it++){
   if(!trace(s,5,inc,x,z,w,true,p,hit))break;
   double rx=a-p.x,ry=b-p.y;
   if(fabs(rx)+fabs(ry)<1.e-11){
    rays[4*k]=x;rays[4*k+1]=z;rays[4*k+2]=inc.y;rays[4*k+3]=inc.z;
    return;
   }
   const double e=2.e-6;
   if(!trace(s,5,inc,x+e,z,w,true,u,hit)||!trace(s,5,inc,x,z+e,w,true,v,hit))break;
   u=u+p*(-1.);v=v+p*(-1.);
   double det=u.x*v.y-u.y*v.x;if(fabs(det)<1.e-20)break;
   x+=e*(v.y*rx-v.x*ry)/det;z+=e*(u.x*ry-u.y*rx)/det;
  }
  atomicAdd(bad,1);
 }
}
D double sqRF(double x){return x*x;}
struct FR {
 DHGeometry inv;
 int j;
 double g[6],geo[8],post;
 D void start(const double*q,const double*tab,int u,int v,int k){
  j=2*k;
  for(int w=0;w<3;++w){
   inv.alpha[w]=q[w];inv.beta[w]=q[3+w];
   g[w]=tab[3*u+w];g[3+w]=tab[3*v+w];
  }
  inv.I.init(g+3);
  inv.X=q[21];inv.T=q[22];inv.gap=q[23];
 }
 D void recover(double x,double t,const double*q){
  DRFrame z;z.make(inv.I,g,inv.alpha,inv.beta,x,t);z.eval(geo);
  post=geo[7]-q[6];
 }
 D void put(const double*s,double*f,const double*q)const{
  for(int i=0;i<60;++i)f[i]=s[i];
  for(int i=0;i<6;++i)f[24+3*(j/2)+i]=g[i];
  for(int i=0;i<4;++i)f[j+i]=geo[i]/FREF;
  for(int i=0;i<3;++i)f[j+12+i]=geo[4+i]*FREF;
  f[15+j]=post*FREF+(j==8?s[23]-FREF*q[7]:0.);
 }
 D double test(const double*f,const double*q,double &cd,double&col)const{
  double err=0.;cd=0.;col=0.;
  for(int w=0;w<3;++w){
   FM a;a.lens(f,w,j,j+3);a.space(geo[7]);
   err=fmax(err,fmax(fabs(a.a-q[w]),fabs(a.b-q[3+w])));
   a.lens(f,w,0,11);
   if(w==1)cd=fabs(a.c+1.);
   a.space(j==8?post:q[7]);
   double r=fmax(fabs(a.a-q[15+w]),fabs(a.b-q[18+w]));
   if(w==1)cd=fmax(cd,r);else col=fmax(col,r);
  }
  return err;
 }
};
// Reference reconstruction, retaining the sign of an intermediate virtual space.
extern "C" __global__ void rfCal(const double*s,const double*Q,double*rep,int*bad){
 int k=threadIdx.x;if(k>=5)return;
 const double*q=Q+k*24;int j=k*2;
 FR a;a.start(q,s+24,k,k+1,k);
 a.recover(q[21],q[22],q);
 double f[60],geom=0.,cd,col;a.put(s,f,q);
 for(int i=0;i<24;i++)geom=fmax(geom,fabs(f[i]-s[i]));
 double e=a.test(f,q,cd,col);double*y=rep+8*k;
 y[0]=q[8];y[1]=q[6];y[2]=geom;y[3]=e;y[4]=cd;y[5]=col;
 for(int h=0;h<2;++h){
  int m=a.inv.fixedGap(a.g,h,FREF);double near=1.e6;
  for(int l=0;l<m;++l){
   double dx=a.inv.xs[l]-q[21],dt=a.inv.ts[l]-q[22];
   near=fmin(near,fabs(dx)+fabs(dt));
  }
  y[6+h]=near;
 }
 if(!(geom<.00003&&cd<1.e-6&&col<1.e-6&&e<1.e-6))atomicAdd(bad,1);
}


D double negative(double x){return sqRF(fmin(x,0.));}
// Reject catastrophic shapes. Use the old apertures only as gentle penalties.
D double shapeRF(const double *s,const double *f,int j){
 double cost=0.,ttl=0.;
 for(int i=0;i<12;i++)ttl+=f[12+i];
 if(!(ttl>15.&&ttl<138.&&f[23]>4.))return -1.;
 for(int i=j;i<=j+3;i++){
  double t=f[12+i];
  if(!(t>((i%2)?1.e-8:.94)&&fabs(f[i])*s[42+i]<1.04))return -1.;
  if(!(i%2))cost+=negative(t-2.);
 }
 for(int i=j?j-1:0;i<=j+3&&i<11;++i){
  int h=i&~1;double r=fmax(s[42+h],s[43+h]);
  if(i%2)r=fmin(r,fmax(s[44+h],s[45+h]));
  double d=f[12+i]-sag(f[i],r)+sag(f[i+1],r)-(i%2?0.:1.);
  if(!(d>-2.6))return -1.;
  cost+=negative(d);
 }
 return cost+negative(f[23]-10.)+.02*negative(80.-ttl);
}
__device__ __noinline__ double probeRF(const double*f,const double*rays,double &shift,int &started){
 double vs=0.,vu=0.,us=0.;
 #pragma unroll 1
 for(int field=0;field<2;++field){
  double y0=0.,v0=0.,h=field?1./18.:1./6.;
  double err=0.,cross=0.,den=0.;
  #pragma unroll 1
  for(int w=0;w<3;++w){
   #pragma unroll 1
   for(int i=field?2:0;i<(field?8:2);i++){
    const double*r=rays+4*(8*w+i);
    V ray={0.,r[2],r[3]},v;
    Hit q;++started;
    if(!trace(f,5,ray,r[0],r[1],w,false,v,q))return -1.;
    double y=q.y-(field?12.3:0.);
    y0+=y;v0+=q.sy;
    err+=sqRF(q.x)+sqRF(y);
    cross+=q.x*q.sx+y*q.sy;
    den+=sqRF(q.sx)+sqRF(q.sy);
   }
  }
  vs+=(err-h*y0*y0)*h;
  vu+=(cross-h*y0*v0)*h;
  us+=(den-h*v0*v0)*h;
 }
 if(!(us>1.e-8))return -1.;
 shift=-vu/us;
 return fmax(0.,5.e5*(vs+vu*shift));
}
__device__ unsigned rfMix(unsigned x){
 x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);
}
D double unitRF(unsigned v){return (rfMix(v)+.5)*2.3283064365386962890625e-10;}
D bool sameRF(const double*a,const double*b){return a[0]==b[0]&&a[1]==b[1]&&a[2]==b[2];}
D int familyRF(FR&z,const double*s,const double*q,int family,int id,I seed,double gapl,double gaph,double scale){
 // 0 T solved, 1 X solved, 2 both original, 3 preserve front power, solve T.
 // optional hashed individual gap targets / displacement.
 int j=z.j;
 z.inv.gap=q[23]*gapl*exp(unitRF(seed+id*71u)*log(gaph/gapl));
 double move=scale*(2.*unitRF(seed+id*19u+unsigned(813*family))-1.);
 z.inv.X=q[21]*(family==3?(s[25+3*(j/2)]-1.)/(z.g[1]-1.):1.)*exp(move);
 z.inv.T=q[22]*exp(move);
 if(family==2){z.inv.xs[0]=z.inv.X;z.inv.ts[0]=z.inv.T;return 1;}
 return z.inv.fixedGap(z.g,family==1,FREF);
}
extern "C" __global__ void rfScan(const double*s,const double*tab,const int*use,I n,I k,
 const double*Q,const double*rays,I family_mask,I minchange,I seed,double gapl,double gaph,double scale,
 double price,double*cost,int*root,unsigned long long*counts,I off){
 int id=off+blockIdx.x*blockDim.x+threadIdx.x;
 if(id>=n*n)return;
 cost[id]=1.e100;root[id]=-1;
 int u=id/n,v=id%n,j=2*k;
 if(!use[u]||!use[v])return;
 const double*q=Q+24*k;
 int change=(!sameRF(tab+3*u,s+24+3*k))+(!sameRF(tab+3*v,s+27+3*k));
 if(change<minchange)return;
 atomicAdd(counts,1ULL);
 FR z;z.start(q,tab,u,v,k);
 double best=1.e95;int code=-1;
 #pragma unroll 1
 for(int kind=0;kind<4;++kind){
  if(!((family_mask>>kind)&1))continue;
  int num=familyRF(z,s,q,kind,id,seed,gapl,gaph,scale);
  if(num)atomicAdd(counts+1,(unsigned long long)num);
  #pragma unroll 1
  for(int l=0;l<num;++l){
   z.recover(z.inv.xs[l],z.inv.ts[l],q);
   double f[60];z.put(s,f,q);
   double p=shapeRF(s,f,j);
   if(!(p>=0.))continue;
   atomicAdd(counts+2,1ULL);
   double cd,col,err=z.test(f,q,cd,col);
   if(!(err<3.e-7&&cd<3.e-7&&col<.06))continue;
   atomicAdd(counts+3,1ULL);
   double shift=0.;int started=0;
   double value=probeRF(f,rays,shift,started);
   atomicAdd(counts+4,(unsigned long long)started);
   if(!(value>=0.&&fabs(shift)<3.))continue;
   atomicAdd(counts+5,1ULL);
   double score=value+price*p+.3*sqRF(shift);
   if(score<best){best=score;code=2*kind+l;}
  }
 }
 if(code>=0){
  cost[id]=best;root[id]=code;atomicAdd(counts+6,1ULL);
 }
}
D void rfMin(double &val,int &id){
 for(int delta=16;delta;delta/=2){
  double v=__shfl_xor_sync(0xffffffff,val,delta);
  int k=__shfl_xor_sync(0xffffffff,id,delta);
  if(v<val||(v==val&&k<id)){val=v;id=k;}
 }
}
extern "C" __global__ void rfCoarse(const double*cost,I m,I bins,double*val,int*pos){
 int k=blockIdx.x*4+threadIdx.x/32,t=threadIdx.x%32;
 double e=1.e90;int id=-1;
 for(int i=k+t*bins;i<m;i+=32*bins)if(cost[i]<e){e=cost[i];id=i;}
 rfMin(e,id);
 if(!t){val[k]=e;pos[k]=id;}
}
extern "C" __global__ void rfRank(double*val,const int*pos,I bins,I quota,int*out,int*cnt){
 __shared__ double tmp[8];__shared__ int ids[8],win,count;
 int t=threadIdx.x;if(!t)count=0;
 __syncthreads();
 for(int r=0;r<quota;++r){
  double e=1.e87;int id=-1;
  for(int i=t;i<bins;i+=256)if(val[i]<e){e=val[i];id=i;}
  rfMin(e,id);
  if(t%32==0){tmp[t/32]=e;ids[t/32]=id;}
  __syncthreads();
  if(t<32){
   e=t<8?tmp[t]:1.e88;id=t<8?ids[t]:-1;
   rfMin(e,id);
   if(!t){win=id;out[r]=id<0?-1:pos[id];if(id>=0){val[id]=1.e90;count++;}}
  }
  __syncthreads();
  if(win<0)break;
 }
 if(!t)*cnt=count;
}
extern "C" __global__ void rfEmit(const double*s,const double*base,const double*tab,I n,I k,const double*Q,
 const double*rays,const int*roots,const int*top,I quota,I seed,double gapl,double gaph,double scale,
 const double*cost,double*Z,double*info,I skip){
 int i=blockDim.x*blockIdx.x+threadIdx.x;if(i>=quota)return;
 int id=top[skip+i],code=roots[id],u=id/n,v=id%n,j=2*k;
 FR z;const double*q=Q+24*k;z.start(q,tab,u,v,k);
 familyRF(z,s,q,code/2,id,seed,gapl,gaph,scale);
 z.recover(z.inv.xs[code%2],z.inv.ts[code%2],q);
 double f[60];z.put(s,f,q);
 double shift,cd,col;int started=0;
 double rms2=probeRF(f,rays,shift,started),err=z.test(f,q,cd,col);
 double*r=info+12*i;
 r[0]=u;r[1]=v;r[2]=code;r[3]=cost[id];r[4]=rms2;r[5]=shift;r[6]=shapeRF(s,f,j);
 r[7]=err;r[8]=cd;r[9]=col;r[10]=z.geo[7];r[11]=z.post;
 for(int mode=0;mode<2;++mode){
  double*d=Z+64*(2*i+mode);
  for(int h=0;h<64;h++)d[h]=base[h];
  for(int h=0;h<6;h++)d[24+3*k+h]=z.g[h];
  d[42+k]=u;d[43+k]=v;
  d[48]=.0002;d[49]=0.;d[50]=16.*(i+skip)+k+1;d[51]=mode;
  if(mode){
   for(int h=j;h<j+4;h++){
    double m=f[25+3*(h/2)];
    d[h]=100.*f[h]*(m-1.)*((h%2)?-1.:1.);
    if(h!=11)d[12+h]=f[12+h]/((h%2)?1.:m);
   }
   d[23]+=shift/.05;
  }
 }
}

