
// Include after r6gpu_rays.cu and r6gpu_opt.cu. All derivatives use the
// actual stop, three wavelengths and one common image plane.
// The shape coordinates are powers and reduced lengths with a fixed scale
// gauge. At fixed coordinates, d-line index changes affect physical c and t.
constexpr int RM=18, RX=23, RD=41, RC=42, RA=5, RK=28;
D int ar(int i){return i==0?12:i==1?2:i==2?16:i==3?21:11;}
D double incstep(int k,double h){return k<=RX?h:h*.06;}
extern "C" __global__ void lagseed(const double*z,double*Z,double h){
 int b=blockIdx.x,t=threadIdx.x;
 if(t>=STRIDE)return;
 double v=z[t];
 if(b){
   int k=(b+1)/2;
   if(t==k)v+=(b%2?1.:-1.)*incstep(k,h)*step_scale(k);
 }
 Z[b*STRIDE+t]=t==51?2.:v;
}
extern "C" __global__ void lagmedium(double*S){
 int b=blockIdx.x,k=threadIdx.x;
 if(k>=RM)return;
 double*s=S+RC*47*b,*u=s+(24+k)*47;
 int f=(k/3)*2;
 double n=s[24+k];
 u[24+k]=1.;
 if(k%3==1){
   u[f]=-s[f]/(n-1.);
   u[f+1]=-s[f+1]/(n-1.);
   u[12+f]=s[12+f]/n;
 }
}
// The base geometry pullback covers dc and dt. Add the explicit dn derivative
// of Snell's formula. Unaffected colour columns in Y must be initialised to 0.
extern "C" __global__ void lagdn(const double*Y,I n,I N,double*X){
 int j=blockIdx.x*blockDim.x+threadIdx.x,m=30*N+12;
 if(j>=RM*n*m)return;
 int b=j/(RM*m),k=j/m%RM,i=j%m;
 X[(b*RC+24+k)*m+i]+=Y[(b*45+25+k)*m+i];
}
extern "C" __global__ void lagdot(const double*W,I N,double*grad,double*gn){
 int b=blockIdx.y,k=blockIdx.x,t=threadIdx.x,m=30*N;
 const double*r=W+b*RC*m;
 if(b>0&&k>=RC)return;
 int u=b==0?k/RC:0,v=k%RC;
 double s=0.;
 for(int i=t;i<m;i+=blockDim.x)s=fma(r[u*m+i],r[v*m+i],s);
 s=sumblock(s);
 if(!t){
   if(u==0)grad[b*RC+v]=v?2.*s:s;
   if(b==0)gn[u*RC+v]=2.*s;
 }
}
extern "C" __global__ void lagmu(const double*g,const double*A,double*mu,double*diag){
 double M[RA][RA+1];
 for(int i=0;i<RA;i++){
   for(int j=0;j<=RA;j++){
     const double*y=(j==RA?g:A+RC*ar(j));
     double v=0.;
     for(int k=1;k<=RX;k++)v+=A[ar(i)*RC+k]*y[k];
     M[i][j]=v;
   }
 }
 for(int k=0;k<RA;k++){
   double z=M[k][k];
   for(int j=k;j<=RA;j++)M[k][j]/=z;
   for(int i=0;i<RA;i++)if(k!=i){
     z=M[i][k];for(int j=k;j<=RA;j++)M[i][j]-=z*M[k][j];
   }
 }
 for(int i=0;i<RA;i++)mu[i]=M[i][RA];
 double mx=0.;
 for(int j=1;j<=RX;j++){
   double z=g[j];for(int i=0;i<RA;i++)z-=mu[i]*A[ar(i)*RC+j];
   mx=fmax(mx,fabs(z));
 }
 diag[0]=g[0]/625.;diag[1]=mx;
}
D double eulerR(const double*g,const double*A,const double*mu,int b,int k){
 double v=g[b*RC+k];
 for(int a=0;a<RA;a++)v-=mu[a]*A[(CNUM*b+ar(a))*RC+k];
 return v;
}
extern "C" __global__ void laghess(const double*g,const double*A,const double*mu,double h,double*H){
 int k=blockIdx.x+1,j=threadIdx.x+1;
 if(j>RD)return;
 H[(j-1)*RD+k-1]=(eulerR(g,A,mu,2*k-1,j)-eulerR(g,A,mu,2*k,j))/(2.*incstep(k,h));
}

// Estimate the Lagrangian Hessian with two h grids. For orientation
// diagnostics store the disagreement before symmetric averaging.
// model 0 = GN. model 1 = Richardson extrapolation for the same KKT system.
extern "C" __global__ void lagmodel(const double*coarse,const double*fine,const double*GN,
                                    double*models,double*diag){
 int t=threadIdx.x;
 double diff=0.,mag=0.,as=0.;
 for(int k=t;k<RD*RD;k+=blockDim.x){
   int i=k/RD,j=k%RD,u=j*RD+i;
   double x=(4.*fine[k]-coarse[k])/3.,y=(4.*fine[u]-coarse[u])/3.;
   models[k]=GN[(i+1)*RC+j+1];
   models[RD*RD+k]=.5*(x+y);
   diff+=sqr(x-fine[k]);mag+=sqr(x);as+=sqr(x-y);
 }
 diff=sumblock(diff);mag=sumblock(mag);as=sumblock(as);
 if(!t){diag[2]=sqrt(diff);diag[3]=sqrt(mag);diag[4]=sqrt(as);}
}
D double syscoef(const double*H,const double*A,int i,int j,double ridge){
 if(i<RX&&j<RX)return H[i*RD+j]+(i==j?ridge:0.);
 if(i>=RX&&j>=RX)return 0.;
 return i>=RX?-A[ar(i-RX)*RC+j+1]:-A[ar(j-RX)*RC+i+1];
}
D double rhsc(const double*H,const double*A,int i,int j){
 return i>=RX?A[ar(i-RX)*RC+RX+j+1]:-H[i*RD+RX+j];
}
// Simultaneously eliminate the geometry and differentiate contact
// multipliers. Both diagonal signs are consistent with L=M-mu^T a.
extern "C" __global__ void lagkkt(const double*models,const double*A,double ridge,
                                 double*sens,double*diag){
 int b=blockIdx.x,t=threadIdx.x;
 auto H=models+b*RD*RD;auto S=sens+b*RK*RM;
 __shared__ double q[RK][RK+RM],row[RK+RM],fac[RK],pivot;
 __shared__ int f;
 for(int k=t;k<RK*(RK+RM);k+=blockDim.x){
   int i=k/(RK+RM),j=k%(RK+RM);
   q[i][j]=j<RK?syscoef(H,A,i,j,ridge):rhsc(H,A,i,j-RK);
 }
 __syncthreads();
 for(int k=0;k<RK;k++){
   if(!t){
     int u=k;for(int i=k+1;i<RK;i++)if(fabs(q[i][k])>fabs(q[u][k]))u=i;
     pivot=q[u][k];f=u;
   }
   __syncthreads();
   if(t<RK+RM){
     row[t]=q[f][t]/pivot;
     if(k!=f)q[f][t]=q[k][t];
   }
   __syncthreads();
   if(t<RK)fac[t]=q[t][k];
   __syncthreads();
   for(int l=t;l<RK*(RK+RM);l+=blockDim.x){
     int i=l/(RK+RM),j=l%(RK+RM);
     if(j>=k)q[i][j]=i==k?row[j]:q[i][j]-fac[i]*row[j];
   }
   __syncthreads();
 }
 double r1=0.,r2=0.;
 for(int k=t;k<RK*RM;k+=blockDim.x){
   int i=k/RM,j=k%RM;
   S[k]=q[i][RK+j];
   double r=-rhsc(H,A,i,j);
   for(int k0=0;k0<RK;k0++)r+=syscoef(H,A,i,k0,ridge)*q[k0][RK+j];
   if(i<RX)r1+=r*r;else r2+=r*r;
 }
 r1=sumblock(r1);r2=sumblock(r2);
 if(!t){diag[5+3*b]=sqrt(r1);diag[6+3*b]=sqrt(r2);}
}
extern "C" __global__ void lagred(const double*models,const double*A,const double*g,const double*mu,
                                const double*sens,double*red,double*grad,double*diag){
 int b=blockIdx.x,t=threadIdx.x;
 const double*H=models+b*RD*RD,*S=sens+b*RK*RM;
 double *R=red+b*RM*RM;
 if(t<RM&&b==0)grad[t]=eulerR(g,A,mu,0,RX+t+1);
 for(int k=t;k<RM*RM;k+=blockDim.x){
   int i=k/RM,j=k%RM;
   double y=H[(RX+i)*RD+RX+j];
   for(int a=0;a<RX;a++)y+=H[a*RD+i+RX]*S[a*RM+j];
   for(int a=0;a<RA;a++)y-=A[ar(a)*RC+RX+1+i]*S[(RX+a)*RM+j];
   R[k]=y;
 }
 __syncthreads();
 double skew=0.;
 for(int k=t;k<RM*RM;k+=blockDim.x)skew+=sqr(R[k]-R[(k%RM)*RM+k/RM]);
 skew=sumblock(skew);
 if(!t)diag[7+3*b]=sqrt(skew);
}

// Two independent traces per stable/branch-changing rank and model.
// Scan all singles and all 15 labelled pairs. Emit the least cost entry in
// each row of the second-material list, subject to a common local trust set.
struct RPick{double value;int i,j;};
D void rpair(int h,int&i,int&j){
 if(h<6){i=h;j=h;return;}
 int a=h-6;
 for(i=0;i<5;i++){if(a<5-i){j=i+1+a;return;}a-=5-i;}
 j=i;
}
D double matdist(const double*x){
 return sqr(x[1]/.12)+sqr((x[0]-x[2])/.004)+sqr((.3*x[0]-x[1]+.7*x[2])/.00025);
}
D double evalchange(const double*v,int i,int j,const double*d,int m){
 double y=0.;
 #pragma unroll
 for(int k=0;k<3;k++)y+=v[i+k]*d[k];
 if(m==6){
   #pragma unroll
   for(int k=0;k<3;k++)y+=v[j+k]*d[3+k];
 }
 return y;
}
D void deltan(const double*z,const double*g,int i,int j,int p,int q,double*d){
 for(int r=0;r<3;r++){
   d[r]=g[3*p+r]-z[24+i+r];
   d[r+3]=g[3*q+r]-z[24+j+r];
 }
}
extern "C" __global__ void lagscreen(const double*src,const double*g,const int*use,I n,
                 const double*R0,const double*gn,const double*S0,const double*mu,
                 double trust,double rate,RPick*dest,unsigned long long*test){
 int b=blockIdx.z,p=blockIdx.x,f=blockIdx.y,t=threadIdx.x;
 int a,c;rpair(f,a,c);
 int i=a*3,j=c*3,m=a==c?3:6;
 const double*S=S0+b*RK*RM,*R=R0+b*RM*RM;
 __shared__ double sr[RK][6],hr[6][6],v[6];
 for(int u=t;u<RK*6;u+=blockDim.x){
    int r=u/6,k=u%6,z0=k<3?i+k:j+k-3;
    sr[r][k]=S[r*RM+z0];
    if(r<6)hr[r][k]=R[(r<3?i+r:j+r-3)*RM+z0];
    if(!r)v[k]=gn[z0];
 }
 __syncthreads();
 int z=(b*21+f)*n+p;
 if(!use[p]||p==int(src[42+a])){
   if(!t){dest[z*2]={1.e90,-1,-1};dest[z*2+1]={1.e90,-1,-1};}
   return;
 }
 double best[2]={1.e90,1.e90};int pick[2]={-1,-1};
 int tested=0,fit=0;
 for(int q=m==3?p+t:t;q<(m==3?p+1:n);q+=blockDim.x){
   if(!use[q]||q==int(src[42+c]))continue;
   tested++;
   double d[6];deltan(src,g,i,j,p,q,d);
   double dist=matdist(d)+(m==6?matdist(d+3):0.);
   if(dist>trust*trust||dist<1.e-20)continue;
   double h=0.;
   for(int k=0;k<m;k++){
     double y=0.;
     for(int l=0;l<m;l++)y=fma(hr[k][l],d[l],y);
     h+=d[k]*(v[k]+.5*y);
   }
   double x2=0.,mx=0.,weak=0.;
   for(int k=0;k<RK;k++){
     double y=0.;
     for(int l=0;l<m;l++)y=fma(sr[k][l],d[l],y);
     if(k<RX){x2+=y*y;mx=fmax(mx,fabs(y));}
     else weak=fmin(weak,mu[k-RX]+y);
   }
   if(!(mx<=trust*1.75))continue;
   fit++;
   h+=rate*(dist*dist+sqr(x2)*.05);
   int u=weak<0.?1:0;
   if(h<best[u]){best[u]=h;pick[u]=q;}
 }
 double u=sumblock(tested),w=sumblock(fit);
 if(!t){
   atomicAdd(test+(b*21+f)*2,(unsigned long long)u);
   atomicAdd(test+(b*21+f)*2+1,(unsigned long long)w);
 }
 for(int k=0;k<2;k++){
   double y=best[k];int q=pick[k];minblock(y,q);
   if(!t)dest[z*2+k]={y,p,q};
 }
}

extern "C" __global__ void lagpick(const double*src,const double*g,I n,RPick*options,
            const double*grad,const double*S0,const double*R0,const double*mu,
            const double*A,double*Z,double*stat,I keep,double fraction){
 int f=blockIdx.x,b=blockIdx.y,t=threadIdx.x;
 int a,c;rpair(f,a,c);int i=a*3,j=c*3,m=a==c?3:6;
 RPick*pool=options+(b*21+f)*n*2;
 auto S=S0+b*RK*RM;auto R=R0+b*RM*RM;
 for(int id=0;id<keep;id++){
   int loc=-1;double best=1.e80;
   for(int l=t;l<2*n;l+=blockDim.x){
     auto p=pool[l];double y=p.value+(((l%2)==(id%2))?0.:1.e4);
     if(p.j>=0&&y<best){loc=l;best=y;}
   }
   minblock(best,loc);
   if(!t){
     int idx=(f*keep+id)*2+b;
     double*z=Z+idx*STRIDE,*q=stat+idx*10;
     for(int l=0;l<STRIDE;l++)z[l]=src[l];
     z[48]=.01;z[49]=0.;z[50]=f*keep+id;z[51]=b;z[52]=0.;z[53]=0.;
     for(int l=0;l<10;l++)q[l]=0.;
     if(loc<0){z[48]=-1.;q[0]=-1.;}
     else {
       auto pick=pool[loc];pool[loc].j=-1;
       int p=pick.i,s=pick.j;
       double d[6];deltan(src,g,i,j,p,s,d);
       for(int l=0;l<3;l++){
         z[24+i+l]=g[3*p+l];z[24+j+l]=g[3*s+l];
       }
       z[42+a]=p;z[42+c]=s;
       double dz[RK],low=1.e50,maxstep=0.;
       for(int k=0;k<RK;k++){
         dz[k]=evalchange(S+k*RM,i,j,d,m);
         if(k<RX){
           z[k+1]+=fraction*step_scale(k+1)*dz[k];
           maxstep=fmax(maxstep,fabs(dz[k]));
         }else low=fmin(low,mu[k-RX]+dz[k]);
       }
       double linear=evalchange(grad,i,j,d,m),quadratic=0.;
       for(int k=0;k<m;k++)
         quadratic+=.5*d[k]*evalchange(R+(k<3?i+k:j+k-3)*RM,i,j,d,m);
       double amin=1.e50;
       for(int l=0;l<CNUM;l++){
         auto ar0=A+l*RC;
         double v=ar0[0]+evalchange(ar0+RX+1,i,j,d,m);
         for(int k=0;k<RX;k++)v+=ar0[k+1]*dz[k];
         amin=fmin(amin,v);
       }
       q[0]=pick.value;q[1]=linear;q[2]=quadratic;q[3]=low;q[4]=amin;q[5]=maxstep;
       q[6]=a;q[7]=c;q[8]=p;q[9]=s;
     }
   }
   __syncthreads();
 }
}
