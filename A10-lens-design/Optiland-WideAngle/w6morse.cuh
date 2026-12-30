// All eight real glass slots. Normalized variables consist of curvature
// and distance departures from a fixed-power, fixed-reduced-thickness
// substitution plus three dispersion and three absorption coordinates.
constexpr int WM=NZ+3*8;
constexpr int WMD=WM*(WM+1)/2;
DEV int wmOpen(int j){return j<NZ?j:NZ+6*((j-NZ)/3)+(j-NZ)%3;}
DEV double wmStep(int j,double size){
    if(j<NZ)return size*(j<14?.12:1.);
    int k=(j-NZ)%6;
    return size*(k==0?.4:k==1?.03:k==2?.8:1.);
}
DEV void wmShift(const Lens&base,int i,int j,double hi,double hj,Lens&v){
    v=base;
    for(int l=0;l<8;l++){
        if(!(i>=NZ&&(i-NZ)/6==l)&&!(j>=NZ&&(j-NZ)/6==l))continue;
        Glass g=material(base,l);
        double q[6];coords(g,q);
        if(i>=NZ&&(i-NZ)/6==l)q[(i-NZ)%6]+=hi;
        if(j>=NZ&&(j-NZ)/6==l)q[(j-NZ)%6]+=hj;
        subst(v,l,raw(q));
    }
    double z[NZ];encode(v,z);
    if(i>=0&&i<NZ)z[i]+=hi;
    if(j>=0&&j<NZ)z[j]+=hj;
    chart(v,z);
}
KERNEL void wmProbes(const Lens*L,double step,Lens*trial){
    int k=blockIdx.x;
    if(!k){trial[0]=*L;return;}
    int j=(k-1)/2;
    wmShift(*L,j,-1,wmStep(j,step)*(k&1?1.:-1.),0.,trial[k]);
}
// Chain from physical n and alpha to the coordinates in wmShift. Glass
// E3 moves both shared slots via the independent copy at 5, E4 neither.
KERNEL void wmChain(const Lens*base,const Lens*L,const double*rawg,double*dst){
    int i=threadIdx.x;
    if(i>=WPN)return;
    double v=rawg[i];
    if(i>=NZ&&(i-NZ)%6<3){
       int k=(i-NZ)/6,j=(i-NZ)%6;
       const double*gn=rawg+NZ+3*k;
       Glass g=material(*L,k),u=material(*base,k);double q[6];coords(g,q);
       double A=g.n[1]-1.;
       if(j==0){
           v=0.;
           for(int m=0;m<3;m++)v-=gn[m]*(g.n[m]-1.)/q[0];
           int lo=2*k;
           for(int h=lo;h<=lo+1;h++)if(h!=6&&h!=15)
               v+=rawg[h-(h>6)]*(100.*base->a[h])*(u.n[1]-1.)/5.;
           v-=rawg[14+lo-(lo>5)]*base->a[16+lo]*A/(q[0]*u.n[1]);
       }else if(j==1)v=A*(.7*gn[0]-.3*gn[2])/50.;
       else v=A*(gn[0]+gn[2])/1350.;
    }else if(i>=NZ){
       int k=(i-NZ)/6,j=(i-NZ)%6-3;
       v=rawg[NZ+24+3*k+j];
    }
    dst[i]=v;
}
KERNEL void wmDad(const Ref*r,int n,const Ref*origin,double*stat){
    // Guard integer-lag changes. The dense score is only piecewise smooth.
    int t=threadIdx.x;
    if(t<24){
        int b=t/2,j=t%2;
        double u=lag6(r[b],j,n),v=lag6(origin[b],j,n);
        stat[t]=floor(u)==floor(v)?fmin(u-floor(u),1.+floor(u)-u):-1.;
    }
}
// Geometry only. The rim includes both cardinal edges at all FdC fields.
// Select with a maximum, never lower a radius using a derivative.
KERNEL void wmPhysical(const Lens*Ls,Env*env){
    int b=blockIdx.x,t=threadIdx.x;
    const Lens&L=Ls[b];
    bool pupil=t<60,test=pupil||t<60+ND;
    int id=t/5,k=t%5;
    double deg=pupil?10.*(id/3):(test?fdeg(t-60):0.);
    int w=pupil?id%3:1;
    double u=!pupil?0.:k==3?1.:k==4?-1.:0.,v=!pupil?0.:k==1?1.:k==2?-1.:0.;
    Hit out={};int n=0;double walk=1.e4,h[16]={};
    bool ok=!test||shoot(L,w,deg,u,v,out,pupil?h:nullptr,walk,n);
    if(!ok)atomicAdd(&env[b].bad,1);
    if(test&&!pupil)env[b].dist[t-60]=ok?out.y/(ef*tan(PI/180.*deg))-1.:3.;
    for(int j=0;j<16;j++){
        double z=maxwarp(pupil&&ok?h[j]:0.);
        if(!(t&31))maxpos(&env[b].h[j],z);
    }
    double z=maxwarp(test&&ok?1024.-walk:0.);
    if(!(t&31))maxpos(&env[b].walk,z);
}
KERNEL void wmContacts(const double*C,const Quality*q,double h,double*A,int*bad){
    int i=blockIdx.x,k=threadIdx.x;
    int a=2*i+1,b=a+1;
    if(k<NC)A[k*WPN+i]=(C[a*NC+k]-C[b*NC+k])/(2.*wmStep(i,h));
    if(k==0&&(q[a].bad||q[b].bad||q[0].bad))atomicAdd(bad,1);
}
KERNEL void wmHessian(const double*Y,const double*score,double h,double*H,double*err){
    int j=blockIdx.x,t=threadIdx.x;
    if(t<WPN){
        int a=2*j+1,b=a+1;
        double scale=.5/wmStep(j,h);
        H[t*WPN+j]=(Y[a*WPN+t]-Y[b*WPN+t])*scale;
        if(t==0){
            double d=(score[a*9]-score[b*9])*scale;
            err[2*j]=d;err[2*j+1]=d-Y[j];
        }
    }
}
KERNEL void wmExact(const double*Y,const double*A,double*H,double*G){
    int i=threadIdx.x+blockIdx.x*blockDim.x;
    if(i<NZ)H[NZ*NZ+i]=-.5*Y[i];
    if(i<NC*NZ)G[i]=A[(i/NZ)*WPN+i%NZ];
}
KERNEL void wmMultipliers(const Step*step,const double*A,const double*Y,double*mu,double*gr,double*stats){
    int i=threadIdx.x;
    if(i<NC)mu[i]=2.*step->mu[i];
    if(i<WPN){
        double v=Y[i];
        for(int j=0;j<NC;j++)v-=2.*step->mu[j]*A[WPN*j+i];
        gr[i]=v;
    }
    if(!i){
        stats[0]=step->mag;stats[1]=step->nactive;stats[2]=step->primal;
        stats[3]=step->duality;stats[4]=step->stationarity;stats[5]=step->lm;
    }
}

DEV void wmIndex(int b,int&i,int&j){
   int p=0;
   while(b>=p+1){b-=p+1;p++;}
   i=wmOpen(p);j=wmOpen(b);
}
KERNEL void wmMixed(const Lens*L,int start,int len,double step,Lens*states){
    int u=threadIdx.x+blockIdx.x*blockDim.x;
    if(u>=len)return;
    int b=u+start,i,j;wmIndex(b/8,i,j);
    double h=step*(b&4?.5:1.);
    wmShift(*L,i,j,(b&1?-1.:1.)*wmStep(i,h),(b&2?-1.:1.)*wmStep(j,h),states[u]);
}
KERNEL void wmPenalty(const double*c,const double*c0,const Quality*q,const double*mu,double*pen,int*bad){
    int i=blockIdx.x,t=threadIdx.x;
    double v=sumblock(t<NC?mu[t]*(c[i*NC+t]-c0[t]):0.);
    if(!t){
        pen[i]=v;
        if(q[i].bad||!isfinite(v))atomicAdd(bad,1);
    }
}
KERNEL void wmCurv(double step,const double*pen,double*curv,double*err){
    int b=blockIdx.x,i,j;wmIndex(b,i,j);
    double s=wmStep(i,step)*wmStep(j,step);
    pen+=8*b;
    double a=(pen[0]-pen[1]-pen[2]+pen[3])/(4.*s);
    double d=(pen[4]-pen[5]-pen[6]+pen[7])/s;
    double q=(4.*d-a)/3.;
    curv[WPN*i+j]=curv[WPN*j+i]=q;
    err[WPN*i+j]=err[WPN*j+i]=fabs(d-a);
}
// Equalities are retained according to the multipliers of the feasible
// step. Cross-check bordered solve, null-space curvature and primal system.
constexpr int WMAT=48,WMK=2*NZ;
KERNEL void wmBasis(const double*A,const double*mu,double cutoff,int*which,int*ma,
                double*null,double*check){
   if(threadIdx.x)return;
   double U[NZ][NZ]={};
   int k=0;
   double lo=1.e99;
   // First orthogonalize the active row space. Complete from the
   // canonical directions by choosing the largest remaining projection.
   for(int i=0;i<NC;i++)if(mu[i]>cutoff){
      if(k>=NZ){*ma=-1;return;}
      for(int j=0;j<NZ;j++)U[k][j]=A[WPN*i+j];
      double d=sqrt(dot29(U[k],U[k]));
      for(int h=0;h<2;h++)for(int p=0;p<k;p++){
         double q=dot29(U[k],U[p]);
         for(int j=0;j<NZ;j++)U[k][j]-=q*U[p][j];
      }
      double r=sqrt(dot29(U[k],U[k]));
      if(!(r>1.e-10*d)){*ma=-2;return;}
      lo=fmin(lo,r/d);
      for(int j=0;j<NZ;j++)U[k][j]/=r;
      which[k++]=i;
   }
   *ma=k;
   for(int i=k;i<NZ;i++){
       int pivot=-1;double largest=0.;
       for(int j=0;j<NZ;j++){
           double v=1.;
           for(int q=0;q<i;q++)v-=sq(U[q][j]);
           if(v>largest){largest=v;pivot=j;}
       }
       if(pivot<0){*ma=-3;return;}
       U[i][pivot]=1.;
       for(int h=0;h<2;h++)for(int j=0;j<i;j++){
           double t=dot29(U[i],U[j]);
           for(int p=0;p<NZ;p++)U[i][p]-=t*U[j][p];
       }
       double r=sqrt(dot29(U[i],U[i]));
       for(int j=0;j<NZ;j++)null[(i-k)*NZ+j]=U[i][j]/=r;
   }
   double err=0.,gap=0.;
   for(int i=k;i<NZ;i++){
       for(int j=0;j<NZ;j++)err=fmax(err,fabs(dot29(U[i],U[j])-(i==j?1.:0.)));
       for(int j=0;j<k;j++)gap=fmax(gap,fabs(dot29(U[i],A+which[j]*WPN)));
   }
   check[0]=lo;check[1]=err;check[2]=gap;
}
KERNEL void wmNull(const double*M,const double*B,int n,int stride,double*H){
   int i=blockIdx.x,j=threadIdx.x;
   if(j>=n)return;
   double v=0.;
   for(int l=0;l<NZ;l++){
       double s=dot29(M+stride*l,B+j*NZ);
       v=fma(s,B[i*NZ+l],v);
   }
   H[n*i+j]=v;
}
// Dense symmetric Jacobi on a device buffer. Record rotations in columns.
// Small KKT geometry diagnostics are independent of the library backends.
KERNEL void wmEigen(double*A,int n,double*E,double*V,double*stats){
   int t=threadIdx.x;
   __shared__ double cs,sn,zz;
   __shared__ int go,changed;
   if(t<n)for(int j=0;j<n;j++)V[t*n+j]=double(t==j);
   __syncthreads();
   int loop=0;
   for(;loop<32;loop++){
      if(!t)changed=0;
      __syncthreads();
      for(int i=0;i<n-1;i++)for(int j=i+1;j<n;j++){
          if(!t){
             double a=A[i*n+i],b=A[j*n+j],d=A[i*n+j];
             go=fabs(d)>1.e-15*fmax(1.e-18,sqrt(fabs(a*b)));
             if(go){
                double w=.5*(b-a)/d,v=copysign(1.,w)/(fabs(w)+hypot(1.,w));
                cs=rsqrt(1.+v*v);sn=v*cs;
                A[i*n+i]=a-v*d;A[j*n+j]=b+v*d;
                A[i*n+j]=A[j*n+i]=0.;changed++;
             }
          }
          __syncthreads();
          if(go&&t<n){
              if(t!=i&&t!=j){
                  double x=A[t*n+i],y=A[t*n+j];
                  A[i*n+t]=A[t*n+i]=cs*x-sn*y;
                  A[j*n+t]=A[t*n+j]=sn*x+cs*y;
              }
              double x=V[t*n+i],y=V[t*n+j];
              V[t*n+i]=cs*x-sn*y;V[t*n+j]=sn*x+cs*y;
          }
          __syncthreads();
      }
      if(!changed)break;
   }
   if(!t){
      double maxoff=0.;
      for(int i=0;i<n;i++)for(int j=0;j<n;j++)if(i!=j)maxoff=fmax(maxoff,fabs(A[i*n+j]));
      stats[0]=loop;stats[1]=maxoff;
      for(int i=0;i<n;i++){
          int p=i;
          for(int j=i+1;j<n;j++)if(A[j*n+j]<A[p*n+p])p=j;
          double v=A[p*n+p];A[p*n+p]=A[i*n+i];A[i*n+i]=E[i]=v;
          if(p!=i)for(int u=0;u<n;u++){
             double y=V[u*n+i];V[u*n+i]=V[u*n+p];V[u*n+p]=y;
          }
      }
   }
}

// Block symmetric KKT solve with congruence scaling.
// K=[ Hzz -Az'; -Az 0 ], rhs=[-Hzg; Ag]. Complete right hand sides,
// including responses to index and absorption in each real material.
KERNEL void wmSchur(const double*H,const double*A,const int*act,int ma,double eta,
         double*workspace,double*resp,double*detail,int*failure){
   int t=threadIdx.x,m=NZ+ma,n=m+WMAT;
   __shared__ double scale[WMK],row[WMK+WMAT],col[WMK],minp;
   __shared__ int p;
   if(t<NZ)scale[t]=rsqrt(fmax(1.e-14,fabs(H[WPN*t+t]+eta)));
   if(!t)minp=1.e99;
   __syncthreads();
   if(t>=NZ&&t<m){
       double v=0.;
       for(int j=0;j<NZ;j++)v+=sq(A[act[t-NZ]*WPN+j]*scale[j]);
       scale[t]=rsqrt(fmax(1.e-24,v));
   }
   __syncthreads();
   for(int r=t;r<m*n;r+=blockDim.x){
      int i=r/n,j=r%n;double u;
      if(j<m){
          if(i<NZ&&j<NZ)u=H[i*WPN+j]+(i==j?eta:0.);
          else if(i>=NZ&&j>=NZ)u=0.;
          else if(i>=NZ)u=-A[act[i-NZ]*WPN+j];
          else u=-A[act[j-NZ]*WPN+i];
          u*=scale[j];
      }else u=i<NZ?-H[i*WPN+NZ+j-m]:A[act[i-NZ]*WPN+NZ+j-m];
      workspace[r]=u*scale[i];
   }
   __syncthreads();
   #pragma unroll 1
   for(int k=0;k<m;k++){
      if(!t){
          p=k;
          for(int i=k+1;i<m;i++)if(fabs(workspace[n*i+k])>fabs(workspace[n*p+k]))p=i;
          minp=fmin(minp,fabs(workspace[n*p+k]));
          if(!(minp>1.e-12))*failure=1;
      }
      __syncthreads();
      if(*failure)return;
      if(t<n)row[t]=workspace[n*p+t]/workspace[n*p+k];
      __syncthreads();
      if(p!=k&&t<n)workspace[n*p+t]=workspace[n*k+t];
      __syncthreads();
      if(t<m)col[t]=workspace[n*t+k];
      __syncthreads();
      for(int r=t;r<m*n;r+=blockDim.x){
          int i=r/n,j=r%n;
          if(j>=k)workspace[r]=i==k?row[j]:fma(-col[i],row[j],workspace[r]);
      }
      __syncthreads();
   }
   if(!t)detail[0]=minp;
   for(int r=t;r<m*WMAT;r+=blockDim.x){
      int i=r/WMAT,j=r%WMAT;resp[r]=workspace[i*n+m+j]*scale[i];
   }
}
KERNEL void wmReduce(const double*H,const double*A,const int*act,int ma,double eta,
         const double*resp,double*R,double*upper,double*lower){
   int i=blockIdx.x,j=threadIdx.x;
   if(j>=WMAT)return;
   double s=H[(NZ+i)*WPN+NZ+j];
   for(int k=0;k<NZ;k++)s=fma(H[(NZ+i)*WPN+k],resp[k*WMAT+j],s);
   for(int k=0;k<ma;k++)s=fma(-A[act[k]*WPN+NZ+i],resp[(NZ+k)*WMAT+j],s);
   R[i*WMAT+j]=s;
   if(i<NZ){
       double q=H[i*WPN+NZ+j]+eta*resp[i*WMAT+j];
       for(int k=0;k<NZ;k++)q=fma(H[i*WPN+k],resp[k*WMAT+j],q);
       for(int k=0;k<ma;k++)q=fma(-A[act[k]*WPN+i],resp[(NZ+k)*WMAT+j],q);
       upper[i*WMAT+j]=fabs(q);
   }
   if(i<ma){
       const double*u=A+act[i]*WPN;double q=u[NZ+j];
       for(int k=0;k<NZ;k++)q=fma(u[k],resp[k*WMAT+j],q);
       lower[i*WMAT+j]=fabs(q);
   }
}
KERNEL void wmRayVerify(const double*H,const double*E,const double*V,int n,double*res){
   int i=blockIdx.x,j=threadIdx.x;
   if(j>=n)return;
   double v=-E[j]*V[i*n+j];
   for(int k=0;k<n;k++)v=fma(H[i*n+k],V[k*n+j],v);
   res[i*n+j]=fabs(v);
}

