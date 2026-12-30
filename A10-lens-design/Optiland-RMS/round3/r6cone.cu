// Reduced quadratic at every actual (partly continuous) optical system.
// Coordinates x are the 23 scaled geometry parameters and
// d are the raw physical F, d, C indices in six positions.
// Column zero carries residual and contact offsets. Optical differentiation
// is provided by r6lag.py::batch42. No host-side arithmetic for the model.
constexpr int CS=19;
D int ci(int k){return k?23+k:0;}
D double ci_mat(const double*U,const double*A,int i,int j,double reg){
  if(i<RX&&j<RX)return U[RC*(i+1)+j+1]+(i==j?reg:0.);
  if(i>=RX&&j>=RX)return 0.;
  return i>=RX?-A[RC*ar(i-RX)+1+j]:-A[RC*ar(j-RX)+1+i];
}
D double ci_rhs(const double*U,const double*A,int i,int j){
  return i<RX?-U[(i+1)*RC+ci(j)]:A[ar(i-RX)*RC+ci(j)];
}
extern "C" __global__ void cgram(const double*W,I n,double*U){
  int b=blockIdx.y,t=threadIdx.x,k=blockIdx.x;
  W+=b*RC*n;double v=0.;
  for(int i=t;i<n;i+=blockDim.x)v=fma(W[(k/RC)*n+i],W[(k%RC)*n+i],v);
  v=sumblock(v);
  if(!t)U[b*RC*RC+k]=v;
}
extern "C" __global__ void ckkt(const double*U,const double*A,double reg,const int*bad,double*S,double*diag){
  constexpr int M=RK+CS;
  int b=blockIdx.x,t=threadIdx.x;
  U+=b*RC*RC;A+=b*40*RC;S+=b*RK*CS;diag+=b*8;
  __shared__ double q[RK][M],fac[RK],r[M],pivot;
  __shared__ int f,failed;
  if(!t)failed=bad[b]!=0;
  for(int l=t;l<RK*M;l+=blockDim.x){
    int i=l/M,j=l%M;
    q[i][j]=j<RK?ci_mat(U,A,i,j,reg):ci_rhs(U,A,i,j-RK);
  }
  __syncthreads();
  for(int i=0;i<RK;i++){
    if(!t){
      f=i;
      for(int j=i+1;j<RK;j++)if(fabs(q[j][i])>fabs(q[f][i]))f=j;
      pivot=q[f][i];
      if(!(fabs(pivot)>1.e-18)){failed=1;pivot=1.;}
    }
    __syncthreads();
    if(t<M){
      r[t]=q[f][t]/pivot;
      if(f!=i)q[f][t]=q[i][t];
    }
    __syncthreads();
    if(t<RK)fac[t]=q[t][i];
    __syncthreads();
    for(int l=t;l<RK*M;l+=blockDim.x){
      int row=l/M,j=l%M;
      if(j>=i)q[row][j]=row==i?r[j]:fma(-fac[row],r[j],q[row][j]);
    }
    __syncthreads();
  }
  double up=0.,low=0.,den=0.;
  for(int l=t;l<RK*CS;l+=blockDim.x){
    int i=l/CS,j=l%CS;
    S[l]=failed?0.:q[i][RK+j];
    double p=ci_rhs(U,A,i,j),e=-p;
    for(int k=0;k<RK;k++)e=fma(ci_mat(U,A,i,k,reg),q[k][RK+j],e);
    if(i<RX){up+=e*e;den+=p*p;}else low+=e*e;
  }
  up=sumblock(up);low=sumblock(low);den=sumblock(den);
  if(!t){
    diag[0]=failed;diag[1]=sqrt(up/fmax(1.,den));diag[2]=sqrt(low);
    diag[3]=U[0]/625.;
  }
}
extern "C" __global__ void cproj(const double*W,const double*S,I n,double*V){
  int b=blockIdx.z,j=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=n)return;
  W+=b*RC*n;S+=b*RK*CS;
  double v=W[ci(j)*n+i];
  for(int l=0;l<RX;l++)v=fma(S[l*CS+j],W[(1+l)*n+i],v);
  V[(b*CS+j)*n+i]=v;
}
// Positive diagonal material regularization acts on the three independent
// quantities n_d, n_F-n_C, 0.3 n_F - n_d + 0.7 n_C, in physical n space.
D double cprior(int i,int j){
  if(i==0||j==0||(i-1)/3!=(j-1)/3)return 0.;
  i=(i-1)%3;j=(j-1)%3;
  double x=(i==1&&j==1)?1./sqr(.12):0.;
  x+=(1.-i)*(1.-j)/sqr(.004);
  x+=(i==0?.3:i==1?-1.:.7)*(j==0?.3:j==1?-1.:.7)/sqr(.00025);
  return x;
}
extern "C" __global__ void cmetric(const double*V,const double*S,I n,double reg,double price,double*Q){
  int k=blockIdx.x,b=blockIdx.y,t=threadIdx.x,i=k/CS,j=k%CS;
  double a=0.;V+=b*CS*n;S+=b*RK*CS;
  for(int u=t;u<n;u+=blockDim.x)a=fma(V[i*n+u],V[j*n+u],a);
  a=sumblock(a);
  if(t)return;
  for(int u=0;u<RX;u++)a=fma(reg*S[u*CS+i],S[u*CS+j],a);
  Q[b*CS*CS+k]=a+price*cprior(i,j);
}
D double cd3(const double*g,const double*u){return g[0]*u[0]+g[1]*u[1]+g[2]*u[2];}
D double cq3(const double*Q,const double*u){
  return u[0]*cd3(Q,u)+u[1]*cd3(Q+CS,u)+u[2]*cd3(Q+2*CS,u);
}
// Choose real substitutions from disjoint groups, minimising the
// reduced one-element model at the anchor within geometric shells.
extern "C" __global__ void cnominate(const double*Q,const double*anchor,const double*g,const int*use,
                        I n,I width,I skip,double trust,int*nom,double*value){
   int t=threadIdx.x,k=blockIdx.x,h=3*k+1;
   extern __shared__ double score[];
   for(int i=t;i<n;i+=blockDim.x){
     double u[3];
     for(int j=0;j<3;j++)u[j]=g[3*i+j]-anchor[24+3*k+j];
     double d=matdist(u),v=2.*cd3(Q+h,u)+cq3(Q+h*CS+h,u);
     score[i]=(use[i]&&d>1.e-20&&d<=trust*trust)?v:1.e90;
   }
   __syncthreads();
   for(int j=0;j<width+skip;j++){
     double a=1.e80;int m=-1;
     for(int i=t;i<n;i+=blockDim.x)if(score[i]<a){a=score[i];m=i;}
     minblock(a,m);
     if(!t){
       if(m>=0)score[m]=1.e90;
       if(j>=skip){nom[6*(j-skip)+k]=m;value[6*(j-skip)+k]=a;}
     }
     __syncthreads();
   }
}


// Competing catalogue oracles at each stage. Both use the same conditional
// matrix and a single exact line minimisation. The conventional arm
// minimises linear cost. The other minimises the complete quadratic over
// the individual segments. A common, discrete Gauss-Seidel finish takes
// one actual vertex per glass. There is no fractional material at exit.
D double cd19(const double*a,const double*b){
   double r=0.;for(int j=0;j<CS;j++)r=fma(a[j],b[j],r);return r;
}
extern "C" __global__ void cstep(double*z,const double*g,const int*use,I n,
    const int*nom,const double*Q0,const double*S,const double*A,
    I left,I rounds,double radius,double scale,double *diag,double*trail,int*choices){
  int b=blockIdx.x,p=b>>1,t=threadIdx.x,arm=b&1,lock=p%6;
  int target=nom[p];
  z+=64*b;diag+=8*b;S+=b*RK*CS;A+=b*40*RC;
  __shared__ double y[CS],H[CS*CS],grad[CS],base[18],ws[3],alpha,oldprice,wt;
  __shared__ int idx[6];
  __shared__ double adj[RK];
  if(t<CS){
    y[t]=t&&((t-1)/3==lock)?(g[3*target+(t-1)%3]-z[23+t])/left:0.;
    if(t==0)y[0]=1.;
  }
  if(t<18)base[t]=z[24+t];
  if(t<6)idx[t]=t==lock?target:-1;
  for(int j=t;j<CS*CS;j+=blockDim.x)H[j]=Q0[CS*CS*b+j];
  __syncthreads();
  for(int it=0;it<=rounds*6;it++){
     if(t<CS)grad[t]=cd19(H+t*CS,y);
     __syncthreads();
     if(it==0&&!t)oldprice=cd19(y,grad);
     if(it==rounds*6)break;
     int k=(it+p/6+(left%6))%6,h=1+3*k;
     if(k==lock){
       if(!t){choices[b*rounds*6+it]=target;trail[b*rounds*6+it]=0.;}
       __syncthreads();
       continue;
     }
     double val=1.e99;int best=-1;
     double rad=left==1?1.:radius;
     for(int j=t;j<n;j+=blockDim.x)if(use[j]){
       double d[3];
       for(int i=0;i<3;i++)d[i]=rad*(g[j*3+i]-base[3*k+i])-y[h+i];
       double l=cd3(grad+h,d),v=2.*l;
       if(left==1||arm){
         double a=fmax(0.,cq3(H+CS*h+h,d));
         double s=left==1?1.:fmin(1.,fmax(0.,-l/fmax(a,1.e-30)));
         v=s*(v+s*a);
       }
       if(v<val){best=j;val=v;}
     }
     minblock(val,best);
     if(!t){
       idx[k]=best;
       for(int i=0;i<3;i++)ws[i]=rad*(g[3*best+i]-base[3*k+i])-y[h+i];
       double l=cd3(grad+h,ws),a=cq3(H+CS*h+h,ws);
       alpha=left==1?1.:fmin(1.,fmax(0.,-l/fmax(a,1.e-30)));
       for(int i=0;i<3;i++)y[h+i]+=alpha*ws[i];
       choices[b*rounds*6+it]=best;
       trail[b*rounds*6+it]=alpha;
     }
     __syncthreads();
  }
  if(t<RK)adj[t]=cd19(S+t*CS,y);
  __syncthreads();
  if(!t){
     double v=cd19(y,grad),m=0.,c=1.e90,low=1.e90,mix=0.;
     for(int j=0;j<RX;j++)m=fmax(m,fabs(adj[j]));
     for(int j=0;j<RA;j++)low=fmin(low,adj[RX+j]);
     for(int j=0;j<40;j++){
        double x=A[j*RC];
        for(int k=0;k<18;k++)x=fma(A[j*RC+24+k],y[1+k],x);
        for(int k=0;k<RX;k++)x=fma(A[j*RC+1+k],adj[k],x);
        c=fmin(c,x);
     }
     for(int j=0;j<6;j++)mix+=matdist(y+1+3*j);
     wt=diag[0]||!isfinite(v+m+mix)?0.:fmin(1.,scale/fmax(m,1.e-20));
     diag[4]=oldprice/625.;diag[5]=v/625.;diag[6]=c;diag[7]=low;
     z[48]=.001;z[49]=0.;z[50]=p+p/15+1;z[51]=arm;z[52]=wt;
  }
  __syncthreads();
  if(t<RX&&wt>0.)z[t+1]+=wt*step_scale(t+1)*adj[t];
  if(t<18){
     int m=idx[t/3];
     double v=base[t]+y[t+1];
     z[24+t]=left==1?g[3*m+t%3]:v;
  }
  if(t<6)z[42+t]=left==1?idx[t]:-1.;
}
extern "C" __global__ void cnreal(const double*z,const double*g,const int*use,I n,const double*origin,
                    double*check){
   int b=blockIdx.x;z+=b*64;
   double dm=0.;int moved=0,mask=0;
   for(int i=0;i<6;i++){
      int j=int(z[42+i]);
      if(j<0||j>=n||!use[j]){check[3*b]=1.e100;return;}
      bool changed=false;
      for(int k=0;k<3;k++){
         dm=fmax(dm,fabs(z[24+i*3+k]-g[3*j+k]));
         if(z[24+i*3+k]!=origin[24+i*3+k])changed=true;
      }
      if(changed){moved++;mask|=1<<i;}
   }
   check[3*b]=dm;check[3*b+1]=moved;check[3*b+2]=mask;
}

