// Simultaneously round all five six-dimensional spectra against the local
// geometry metric. Partial states keep true catalogue records in assigned
// positions. For every parent compute fresh support directions for the
// remaining product of catalogues. No mixed glass can enter the last layer.
constexpr int BW=MS+NA;
KERNEL void deltaBook(const Lens*base,const Glass*cat,int n,double ratio,double*D){
    int i=blockIdx.x*blockDim.x+threadIdx.x,k=blockIdx.y;
    if(i>=n)return;
    double v[6];
    offset(*base,k,cat[i],v);
    for(int j=0;j<6;j++)D[(k*n+i)*6+j]=v[j]*ratio;
}
KERNEL void expandBeam(const double*Q,const double*D,const int*ok,int n,
        const int*order,int depth,int width,const int*ids,int fw,int cd,
        int skipSame,Pick*picks,double*checks){
    int t=threadIdx.x,a=blockIdx.x,b=blockIdx.y;
    const int *at=ids+(b*width+a)*NA;
    int parent=gridDim.x*b+a;
    const int *perm=order+b*NA;int s=perm[depth];
    __shared__ double W[BW][BW+1],p[BW],y[MS],dir[MS],g[MS],line[MS],low[NA],step;
    __shared__ int freeId[NA],winner[NA];
    if(t<NA)freeId[perm[t]]=t>=depth;
    __syncthreads();
    if(t<MS){
      if(t==0)y[0]=1.;
      else{
        int j=(t-1)/6;
        y[t]=freeId[j]?0.:D[6*(j*n+at[j])+(t-1)%6];
      }
    }
    __syncthreads();
    // A feasible initial mixture is unnecessary. Any price gives a valid
    // support inequality. The conditional FW loop seeks tighter ones.
    int lane=t&31,w=t>>5;
    for(int it=0;it<=fw;it++){
      if(t<MS)g[t]=2.*mul31(Q+t*MS,y);
      __syncthreads();
      if(w<NA&&freeId[w]){
        double v=1.e90;int l=-1;
        for(int i=lane;i<n;i+=32)if(ok[i]){
          double z=inner6(g+1+w*6,D+(w*n+i)*6);
          if(z<v){v=z;l=i;}
        }
        bestwarp(v,l);
        if(!lane){low[w]=v;winner[w]=l;}
      }
      __syncthreads();
      if(it==fw)break;
      if(t<MS){
        int k=(t-1)/6;
        dir[t]=(t&&freeId[k])?D[(k*n+winner[k])*6+(t-1)%6]-y[t]:0.;
      }
      __syncthreads();
      if(t<MS)line[t]=mul31(Q+t*MS,dir);
      __syncthreads();
      if(!t)step=fmin(1.,fmax(0.,-.5*mul31(g,dir)/fmax(1.e-27,mul31(line,dir))));
      __syncthreads();
      if(t<MS)y[t]+=step*dir[t];
      __syncthreads();
    }
    // d is the material offset. rho >= 0 multiplies min(g*d)-g*d.
    // Scale price rows before elimination to avoid dividing tiny numbers.
    if(t<NA&&freeId[t]&&t!=s){
      double sc=1./fmax(1.e-18,sqrt(inner6(g+1+6*t,g+1+6*t)));
      low[t]*=sc;
      for(int h=0;h<6;h++)g[1+6*t+h]*=sc;
    }
    __syncthreads();
    for(int k=t;k<BW*BW;k+=blockDim.x){
      int i=k/BW,j=k%BW;
      double v=0.;
      if(i<MS&&j<MS)v=Q[i*MS+j];
      else if(i<MS||j<MS){
        int m=min(i,j),pos=max(i,j)-MS;
        if(freeId[pos]&&pos!=s)v=m==0?.5*low[pos]:((m-1)/6==pos?-.5*g[m]:0.);
      }
      W[i][j]=v;
    }
    __syncthreads();
    double piv=1.e90;
    // Eliminate the freely varying suffix of the quadratic, including
    // interactions with all price multipliers. A failed pivot discards
    // this estimate and explicitly marks the layer as suspect.
    for(int l=depth+1;l<NA;l++)for(int r=0;r<6;r++){
      int h=1+6*perm[l]+r;
      double diag=W[h][h];
      piv=fmin(piv,diag);
      if(t<BW)p[t]=W[h][t]/sqrt(fmax(diag,1.e-24));
      __syncthreads();
      for(int k=t;k<BW*BW;k+=blockDim.x){
        int i=k/BW,j=k%BW;
        W[i][j]-=p[i]*p[j];
      }
      __syncthreads();
    }
    if(t<MS&&t&&freeId[(t-1)/6])y[t]=0.;
    __syncthreads();
    if(t<BW)p[t]=mul31(W[t],y);
    __syncthreads();
    if(!t){
      step=mul31(y,p);checks[parent*2]=piv;
      checks[parent*2+1]=step;
    }
    __syncthreads();
    for(int i=t;i<n;i+=blockDim.x){
      double v=1.e8;
      if(ok[i]&&piv>0.){
        const double*x=D+(s*n+i)*6;
        const int pos=1+6*s;
        // Exact prefix objective after unconstrained suffix elimination.
        double z=step+2.*inner6(p+pos,x);
        for(int j=0;j<6;j++)z+=x[j]*inner6(W[pos+j]+pos,x);
        double rhs[NA],r[NA]={};
        for(int k=0;k<NA;k++){
          int m=MS+k;rhs[k]=p[m]+inner6(W[m]+pos,x);
        }
        // The price QP is concave. Any finite nonnegative iterate yields
        // a valid lower bound in exact arithmetic, even if not converged.
        for(int it=0;it<cd;it++)for(int l=depth+1;l<NA;l++){
          int k=perm[l],m=MS+k;
          double q=-W[m][m],c=rhs[k];
          for(int j=0;j<NA;j++)c+=W[m][MS+j]*r[j];
          if(q>1.e-20)r[k]=fmax(0.,r[k]+c/q);
        }
        double increment=0.;
        for(int k=0;k<NA;k++){
          double c=2.*rhs[k];
          for(int j=0;j<NA;j++)c+=W[MS+k][MS+j]*r[j];
          increment+=r[k]*c;
        }
        z+=fmax(0.,increment);
        bool skip=skipSame&&depth==4&&inner6(x,x)+mul31(y,y)-1.<1.e-14;
        if(!skip&&isfinite(z))v=z;
      }
      picks[parent*n+i]={v,a,i};
    }
}
// Unlike ranking without state carry, all prefix IDs survive reflection
// in the corresponding order. This prevents a duplicate record in a slot.
KERNEL void propagateBeam(const Pick*select,const int*order,int depth,int width,const int*ids,
                            int*next,double*progress){
  int a=blockIdx.x,b=blockIdx.y,t=threadIdx.x;
  const Pick &x=select[b*width+a];int j=order[NA*b+depth];
  if(t<NA)next[(b*width+a)*NA+t]=t==j?x.right:ids[(b*width+x.left)*NA+t];
  if(a==0&&!t){progress[2*b]=x.cost;progress[2*b+1]=select[b*width+width-1].cost;}
}


KERNEL void onPrefix(const int*ids,const double*D,const int n,const double*Q,
    const double*H,const double*G,const double*B,const double*cross,const Step*ref,
    const Pick*select,double*localH,double*localG,double*localC,double*lm,
    double*delta,int*fail,double*error){
    int i=blockIdx.x,t=threadIdx.x;
    __shared__ double d[MS],tmp[MS];
    if(t<MS){
      int k=(t-1)/6;
      d[t]=t?D[6*(k*n+ids[NA*i+k])+(t-1)%6]:1.;
      delta[i*MS+t]=d[t];
    }
    __syncthreads();
    if(t<MS)tmp[t]=mul31(Q+t*MS,d);
    for(int j=t;j<NZ*NZ;j+=blockDim.x)localH[i*NH+j]=H[j];
    for(int j=t;j<NC*NZ;j+=blockDim.x)localG[i*NC*NZ+j]=G[j];
    if(t<NC){
      double v=0.;
      for(int h=0;h<MS;h++)v=fma(B[h*NC+t],d[h],v);
      localC[i*NS*NC+t]=v;
    }
    if(t<NZ){
      double v=0.;
      for(int h=0;h<MS;h++)v=fma(cross[h*NZ+t],d[h],v);
      localH[i*NH+NZ*NZ+t]=-v;
    }
    __syncthreads();
    if(!t){
      lm[i]=ref[0].lm;
      double z=mul31(d,tmp);
      fail[i]=!(select[i].cost<1.e4);
      error[i]=fabs(z-select[i].cost);
    }
}
KERNEL void checkBeam(const int*ids,const double*rows,const double*err,
    int count,int keep,int diverse,int*best,double*stats){
  int t=threadIdx.x;
  __shared__ double costs[8];__shared__ int positions[8];
  double maxerr=0.;int nfit=0;
  for(int i=t;i<count;i+=blockDim.x){
     nfit+=(rows[i*NREC+15]>0.);
     maxerr=fmax(maxerr,err[i]);
  }
  double tot=sumblock(nfit);
  maxerr=maxwarp(maxerr);
  if((t&31)==0)costs[t>>5]=maxerr;
  __syncthreads();
  if(!t){
     stats[0]=tot;stats[1]=costs[0];
     for(int j=1;j<8;j++)stats[1]=fmax(stats[1],costs[j]);
  }
  __syncthreads();
  for(int m=0;m<keep;m++){
    int ix=-1;double v=1.e30;
    for(int i=t;i<count;i+=blockDim.x){
      if(err[i]>2.e-11||rows[i*NREC+15]==0.)continue;
      const int *x=ids+i*NA;
      bool skip=false;
      for(int j=0;j<m&&!skip;j++){
         int r=best[j];if(r<0)continue;
         const int*y=ids+r*NA;
         bool tr=x[1]==y[1]&&x[2]==y[2]&&x[4]==y[4];
         skip=tr&&((x[0]==y[0]&&x[3]==y[3])||(diverse&&m%3!=0));
      }
      double cost=rows[i*NREC+4];
      if(!skip&&cost<v){v=cost;ix=i;}
    }
    bestwarp(v,ix);
    if((t&31)==0){costs[t>>5]=v;positions[t>>5]=ix;}
    __syncthreads();
    if(!t){
      int k=0;
      for(int j=1;j<8;j++)if(costs[j]<costs[k])k=j;
      best[m]=positions[k];
    }
    __syncthreads();
  }
}
KERNEL void beamState(const Lens*start,const int*ids,const int*which,
                      const Glass*cat,const Step*solution,Lens*out){
  int i=blockIdx.x,j=which[i];
  Lens v=start[0];if(j<0){out[i]=v;return;}
  for(int k=0;k<NA;k++)subst(v,slot(k),cat[ids[NA*j+k]]);
  double z[NZ];encode(v,z);
  for(int r=0;r<NZ;r++)z[r]+=solution[NUMD*j].d[r];
  chart(v,z);out[i]=v;
}

