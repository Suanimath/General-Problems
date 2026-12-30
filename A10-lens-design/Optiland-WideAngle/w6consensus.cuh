// Proximal splitting of a coupled spectral metric. All catalogue
// projections use the literal (F,d,C,absorption) row for an element.
// ADMM here is an initialization heuristic on a finite, nonconvex set.
// Its stationarity residual is NOT an optimality certificate.
#define ACDEV __device__ __forceinline__
constexpr int ACN=30, ACT=160, ACR=8;
ACDEV unsigned achash(unsigned v){
   v^=v>>16;v*=0x7feb352du;v^=v>>15;v*=0x846ca68bu;v^=v>>16;return v;
}
ACDEV double acu(unsigned v){
   return 2.32830643653869628906e-10*double(achash(v));
}
// The local 6x6 block may be very anisotropic. Temper its non-diagonal
// part for diversity without ever splicing index and absorption records.
KERNEL void acTable(const double*Q,const double*D,int n,double*tab){
   int i=blockIdx.x*blockDim.x+threadIdx.x,k=blockIdx.y;
   if(i>=n)return;
   const double *x=D+(k*n+i)*6;
   double v=0.,d=0.;
   for(int j=0;j<6;j++){
     const int s=1+6*k;
     v+=x[j]*inner6(Q+(s+j)*MS+s,x);
     d+=x[j]*x[j]*Q[(s+j)*(MS+1)];
   }
   tab[2*(n*k+i)]=v;tab[2*(n*k+i)+1]=d;
}
KERNEL void acBatch(const double*Q,const double*D,const double*tab,const int*ok,int n,
          int offsetB,int steps,int seed,double rho0,double alpha,int cd,int minchange,
          const int*locks,int nlocks,int*ids,Pick*choose,double*report){
   // Five warps, a separate catalogue minimizer in each warp.
   int t=threadIdx.x,lane=t&31,k=t>>5,b=offsetB+blockIdx.x;
   int h=1+k*6,lock=nlocks?locks[(b%nlocks)*NA+k]:-1;
   unsigned salt=achash(seed*31337u+(b+1)*87841u);
   double rho=rho0*exp(4.8*(acu(salt)-.5));
   double mix=(b%3==0)?1.:(b%3==1?.91:.35);
   if(cd)mix=1.;
   double omega=alpha==0.?.80+1.05*acu(salt+2u):alpha;
   // Q is on [1,d]. Partition in R^30, use the leading one only in
   // the right hand side. No constant coordinate is regularized.
   __shared__ double L[ACN][ACN+1],M[ACN][7],rhs[ACN],v[ACN],d[MS],u[ACN],y[ACN];
   __shared__ double tmp[MS],pivot;
   __shared__ int ix[NA],out[NA],history[NA];
   if(t<ACN){
       int s=t-t%6;
       rhs[t]=0.;u[t]=0.;
       for(int j=0;j<6;j++){
          double q=Q[(1+t)*MS+1+s+j];
          M[t][j]=j==t%6?q:q*mix;
       }
       if(b%7){
           // A broad noisy initial dual in units of the diagonal metric.
           double scale=sqrt(2.e-6/fmax(1.e-24,M[t][t%6]));
           u[t]=scale*(2.*acu(salt+411+41*t)-1.);
       }
       d[t+1]=0.;
   }
   if(t<NA){ix[t]=-1;out[t]=-1;history[t]=-1;}
   if(!t){d[0]=1.;pivot=1.e20;}
   __syncthreads();
   for(int i=t;i<ACN*ACN;i+=blockDim.x){
      int r=i/ACN,c=i%ACN;
      L[r][c]=Q[(r+1)*MS+c+1]+(r/6==c/6?rho*M[r][c%6]:0.);
   }
   __syncthreads();
   if(!cd){
      for(int c=0;c<ACN;c++){
         if(t>=c&&t<ACN){
            double s=L[t][c];
            for(int j=0;j<c;j++)s-=L[t][j]*L[c][j];
            if(t==c){
                pivot=fmin(pivot,s/fmax(1.e-26,Q[(1+c)*(MS+1)]));
                L[c][c]=sqrt(fmax(1.e-26,s));
            }else tmp[t]=s;
         }
         __syncthreads();
         if(t>c&&t<ACN)L[t][c]=tmp[t]/L[c][c];
         __syncthreads();
      }
   }
   double best=1.e30,score=1.e30,primal=0.;int when=-1,changes=0,moves=0;
   for(int m=0;m<steps;m++){
      if(!cd){
         if(t<ACN){
            int s=t-t%6;
            double e=-Q[(t+1)*MS];
            for(int j=0;j<6;j++)e+=rho*M[t][j]*(d[1+s+j]-u[s+j]);
            rhs[t]=e;
         }
         __syncthreads();
         if(!t){
           for(int i=0;i<ACN;i++){
              double z=rhs[i];for(int j=0;j<i;j++)z-=L[i][j]*v[j];
              v[i]=z/L[i][i];
           }
           for(int i=ACN-1;i>=0;i--){
              double z=v[i];for(int j=i+1;j<ACN;j++)z-=L[j][i]*v[j];
              v[i]=z/L[i][i];
           }
         }
         __syncthreads();
         if(t<ACN)y[t]=u[t]+omega*v[t]+(1.-omega)*d[t+1];
         __syncthreads();
         if(t<ACN)rhs[t]=-2.*inner6(M[t],y+t-t%6);
      }else{
         // Parallel tempered Jacobi control. Same D, Q, row count and
         // projections as splitting. No solve or accumulated dual.
         if(t<ACN){
            double e=mul31(Q+(t+1)*MS,d)-inner6(M[t],d+1+t-t%6);
            rhs[t]=2.*(e-(m==0?inner6(M[t],u+t-t%6):0.));
         }
      }
      __syncthreads();
      double price=1.e100;int win=-1;
      for(int j=lane;j<n;j+=32){
         if(!ok[j]||(lock>=0&&j!=lock))continue;
         int a=k*n+j;
         double z=mix*tab[2*a]+(1.-mix)*tab[2*a+1]+inner6(rhs+h-1,D+6*a);
         if(z<price){price=z;win=j;}
      }
      bestwarp(price,win);
      if(!lane){
        history[k]=ix[k];
        ix[k]=win;
      }
      __syncthreads();
      if(t<ACN){
        int a=t/6;
        int j=ix[a];
        d[t+1]=j<0?0.:D[(a*n+j)*6+t%6];
        if(!cd)u[t]=y[t]-d[t+1];
      }
      __syncthreads();
      if(t<MS)tmp[t]=mul31(Q+t*MS,d);
      __syncthreads();
      if(!t){
        score=mul31(d,tmp);
        changes=0;int valid=1;
        for(int j=0;j<NA;j++){
           if(inner6(d+1+6*j,d+1+6*j)>1.e-19)changes++;
           if(history[j]!=ix[j])moves++;
           if(ix[j]<0)valid=0;
        }
        if(valid&&changes>=minchange&&score<best){
           best=score;when=m;
           for(int j=0;j<NA;j++)out[j]=ix[j];
        }
        primal=0.;
        if(!cd)for(int i=0;i<ACN;i++)primal+=sq(v[i]-d[i+1])*M[i][i%6];
      }
      __syncthreads();
   }
   if(t<NA)ids[NA*b+t]=out[t]>=0?out[t]:max(0,ix[t]);
   if(!t){
     choose[b]={best,b,when};
     double*p=report+b*ACR;
     p[0]=rho;p[1]=mix;p[2]=omega;p[3]=cd?0.:pivot;
     p[4]=best;p[5]=score;p[6]=primal;p[7]=moves;
   }
}
KERNEL void acValidate(const Pick*proposals,double*rows,double*err,int n){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    if(proposals[i].right<0){
       rows[NREC*i+15]=0.;
       err[i]=0.;
    }
}
#undef ACDEV
