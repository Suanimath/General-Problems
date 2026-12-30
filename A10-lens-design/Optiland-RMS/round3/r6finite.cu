// Join two material catalogues through the measured residual vectors
// and the fixed-contact tangent at the reference. Only its derivatives
// are linearized: the finite catalogue substitution is traced on each side.
// Source is appended to r6mom.cu to share the height-preserving maps.
constexpr int RFN=23,RFQ=28,RFM=1080,RFV=RFM+RFN+40;
RMF int frow(int i){return i==0?12:i==1?2:i==2?16:i==3?21:11;}
RMK void rfload(const double*base,const double*cat,const int*ids,long long width,
                long long skip,long long n,long long off,long long count,double*z){
    int t=threadIdx.x+blockDim.x*blockIdx.x;
    if(t>=count)return;
    int a=off+t;
    double *v=z+64*t;
    for(int j=0;j<64;j++)v[j]=base[j];
    int moves=0;
    rmchange(base,v,cat,ids,3*((a/n)&1),a%n,width,a/(2*n),skip,moves);
    v[51]=2.;v[52]=moves;
}
RMK void rfinverse(const double*gram,const double*A,double eta,double*inv,double*check,int*bad){
    __shared__ double M[RFQ][2*RFQ+1],B[RFQ][RFQ+1],r[2*RFQ],c[RFQ],piv;
    __shared__ int pivot;
    int t=threadIdx.x;
    for(int k=t;k<RFQ*RFQ;k+=blockDim.x){
        int i=k/RFQ,j=k%RFQ;
        double v=0.;
        if(i<RFN&&j<RFN)v=gram[(i+1)*24+j+1]+(i==j?eta:0.);
        if(i>=RFN&&j<RFN)v=-A[24*frow(i-RFN)+j+1];
        if(i<RFN&&j>=RFN)v=-A[24*frow(j-RFN)+i+1];
        M[i][j]=v;B[i][j]=v;M[i][RFQ+j]=i==j;
    }
    if(!t)piv=1.e30;
    __syncthreads();
    for(int k=0;k<RFQ;k++){
        if(!t){
           double h=0.;pivot=k;
           for(int i=k;i<RFQ;i++)if(fabs(M[i][k])>h){h=fabs(M[i][k]);pivot=i;}
           piv=fmin(piv,h);
        }
        __syncthreads();
        if(t<2*RFQ){
            double v=M[pivot][t];
            M[pivot][t]=M[k][t];M[k][t]=v;r[t]=v;
        }
        __syncthreads();
        double p=r[k];
        if(t<RFQ)c[t]=M[t][k];
        __syncthreads();
        for(int j=t;j<RFQ*2*RFQ;j+=blockDim.x){
            int i=j/(2*RFQ),l=j%(2*RFQ);
            double a=r[l]/p;
            M[i][l]=i==k?a:M[i][l]-c[i]*a;
        }
        __syncthreads();
    }
    for(int j=t;j<RFQ*RFQ;j+=blockDim.x)inv[j]=M[j/RFQ][RFQ+j%RFQ];
    if(!t){
       double err=0.,skew=0.,norm=0.;
       for(int i=0;i<RFQ;i++)for(int j=0;j<RFQ;j++){
           double v=0.;for(int a=0;a<RFQ;a++)v+=B[i][a]*M[a][RFQ+j];
           err=fmax(err,fabs(v-double(i==j)));
           skew=fmax(skew,fabs(M[i][RFQ+j]-M[j][RFQ+i]));
           norm=fmax(norm,fabs(M[i][RFQ+j]));
       }
       check[0]=piv;check[1]=err;check[2]=skew;check[3]=norm;check[4]=gram[0];
       if(!(err<1.e-5&&piv>1.e-13&&skew<1.e-6*fmax(1.,norm)))atomicAdd(bad,1);
    }
}
RMF double rfwarp(double v){
    for(int k=16;k;k/=2)v+=__shfl_down_sync(0xffffffffu,v,k);
    return v;
}
RMK void rfcorrect(const double*W,const double*A,const double*inv,const double*z,const double*ray,
       const double*con,const int*bad,double eta,long long n,long long off,
       double*vectors,double*shifts,double*stats,unsigned long long*counts){
    int row=blockIdx.x,a=off+row,t=threadIdx.x,l=t&31,w=t>>5;
    double *x=shifts+a*RFN,*rec=stats+a*6;
    const double*y=ray+row*RFM,*q=con+40*row;
    const int stride=4*n;
    if(bad[row]){
       for(int j=t;j<RFV;j+=blockDim.x)vectors[j*stride+a]=j==0?1.e30:0.;
       if(t<6)rec[t]=t?0.:-1.;
       if(t<RFN)x[t]=0.;
       return;
    }
    __shared__ double b[RFQ],d[RFQ];
    for(int k=w;k<RFN;k+=4){
        double s=0.;
        for(int i=l;i<RFM;i+=32)s=fma(W[RFM*(k+1)+i],.5*W[i]-y[i],s);
        s=rfwarp(s);
        if(!l)b[k]=s;
    }
    if(t<5)b[RFN+t]=q[frow(t)]-.5*A[frow(t)*24];
    __syncthreads();
    if(t<RFQ){
       double s=0.;for(int k=0;k<RFQ;k++)s=fma(inv[t*RFQ+k],b[k],s);
       d[t]=s;if(t<RFN)x[t]=s;
    }
    __syncthreads();
    for(int i=t;i<RFM;i+=blockDim.x){
       double v=y[i]-.5*W[i];
       for(int k=0;k<RFN;k++)v=fma(W[RFM*(k+1)+i],d[k],v);
       vectors[stride*i+a]=v;
    }
    if(t<RFN)vectors[stride*(RFM+t)+a]=sqrt(eta)*d[t];
    if(t<40){
       const double*ar=A+24*t;
       double v=q[t]-.5*ar[0];
       for(int i=0;i<RFN;i++)v=fma(ar[i+1],d[i],v);
       vectors[stride*(RFM+RFN+t)+a]=v;
    }
    __syncthreads();
    if(!t){
       double norm=0.,slack=1.e3,e=0.,m=0.;
       for(int k=0;k<RFN;k++){norm+=d[k]*d[k];m=fmax(m,fabs(d[k]));}
       for(int i=0;i<40;i++)slack=fmin(slack,vectors[stride*(RFM+RFN+i)+a]+.5*A[24*i]);
       for(int i=0;i<5;i++)e=fmax(e,fabs(vectors[stride*(RFM+RFN+frow(i))+a]));
       double moves=z[64*row+52];
       bool ok=isfinite(norm+slack+e)&&e<5.e-6;
       rec[0]=ok?moves:-1.;rec[1]=norm;rec[2]=slack;rec[3]=e;rec[4]=m;rec[5]=0.;
       if(ok)atomicAdd(counts+a/n,1ULL);
    }
}

// Each warp considers 8 fronts x 32 rears. Two shared panels move one
// component per row/column. Each thread accumulates its scores in FP64.
RMK void rftiles(const double*v,const double*stats,long long n,long long offset,
                 long long changes,double penalty,double trust,long long strata,
                 long long chunks,double*tiles){
    int ix=blockIdx.x+offset,jx=blockIdx.y,arm=blockIdx.z;
    int a=32*ix,b=32*jx,t=threadIdx.x,l=t%32,w=t/32;
    int head=arm*2*n,step=4*n;
    __shared__ double X[32][33],Y[32][33];
    double sums[8]={};
    #pragma unroll 1
    for(int k=0;k<RFV;k+=32){
        for(int r=w;r<32;r+=4){
           int src=(k+r)*step+head;
           X[r][l]=k+r<RFV&&a+l<n?v[src+a+l]:0.;
           Y[r][l]=k+r<RFV&&b+l<n?v[src+n+b+l]:0.;
        }
        __syncthreads();
        #pragma unroll 4
        for(int r=0;r<32;r++){
            double y=Y[r][l];
            #pragma unroll
            for(int i=0;i<8;i++){
               double q=X[r][w*8+i]+y;
               double f=(k+r<RFM+RFN)?q:fmin(0.,q);
               sums[i]=fma(f,(k+r<RFM+RFN)?f:penalty*f,sums[i]);
            }
        }
        __syncthreads();
    }
    double rmove=b+l<n?stats[6*(head+n+b+l)]:-1.;
    double rpen=b+l<n?stats[6*(head+n+b+l)+1]:0.;
    for(int i=0;i<8;i++){
        int f=a+8*w+i;
        double x=f<n?stats[6*(head+f)]:-1.;
        bool allow=(x>=0.&&rmove>=0.&&x+rmove>=changes&&f<n);
        double score=allow?sums[i]+trust*(stats[6*(head+f)+1]+rpen):1.e70;
        int j=b+l;
        for(int k=16;k>=strata;k/=2){
            double v2=__shfl_down_sync(0xffffffffu,score,k);
            int j2=__shfl_down_sync(0xffffffffu,j,k);
            if(l+k<32&&(v2<score||(v2==score&&j2<j))){j=j2;score=v2;}
        }
        if(l<strata&&f<n){
           int id=(((arm*n+f)*strata+l)*chunks+jx)*2;
           tiles[id]=score;tiles[id+1]=j;
        }
    }
}
RMK void rfpack(const double*tiles,long long rows,long long chunks,double*table){
    int row=blockIdx.x*blockDim.x+threadIdx.x;
    if(row>=rows)return;
    int choice=-1;double val=1.e65;
    for(int k=0;k<chunks;k++){
       double y=tiles[(row*chunks+k)*2];
       if(y<val){choice=int(tiles[(row*chunks+k)*2+1]);val=y;}
    }
    table[2*row]=val;table[2*row+1]=choice;
}
RMK void rfrank(const double*base,const double*cat,const int*ids,const double*table,
         long long n,long long width,long long skip,long long count,long long strata,
         long long seed,const double*shifts,const double*stats,const double*v,
         double eta,double penalty,double trust,double*x,double*details,int*bad){
    int k=blockIdx.x,arm=blockIdx.y,t=threadIdx.x,r=k%strata,blocks=count/strata;
    int head=arm*2*n;
    double cost=1.e58;int a=-1;
    for(int j=t;j<n;j+=128){
       if(((j+17*r+seed)%blocks)!=k/strata)continue;
       double b=table[((arm*n+j)*strata+r)*2];
       if(b<cost){cost=b;a=j;}
    }
    rmmin(cost,a);
    if(t)return;
    if(a<0){atomicAdd(bad,1);return;}
    int b=int(table[((arm*n+a)*strata+r)*2+1]);
    int i=head+a,j=head+n+b,ix=k*2+arm;
    double*z=x+64*ix;
    for(int h=0;h<64;h++)z[h]=base[h];
    int moves=0;rmchange(base,z,cat,ids,0,a,width,arm,skip,moves);
    rmchange(base,z,cat,ids,3,b,width,arm,skip,moves);
    z[50]=k+1+(k/15);z[51]=arm;z[52]=moves;
    double maxstep=0.,norm=0.,W=0.,C=0.,slack=1.e40;
    for(int h=0;h<RFN;h++){
       double delta=shifts[i*RFN+h]+shifts[j*RFN+h];
       z[1+h]+=(h>=11&&h<22?3.:1.)*delta;
       maxstep=fmax(maxstep,fabs(delta));norm+=delta*delta;
    }
    for(int h=0;h<RFV;h++){
       double s=v[4*n*h+i]+v[4*n*h+j];
       if(h<RFM)W+=s*s;
       else if(h>=RFM+RFN){slack=fmin(slack,s);C+=rmsq(fmin(0.,s));}
    }
    double prior=stats[6*i+1]+stats[6*j+1];
    double err=fabs(W+eta*norm+penalty*C+trust*prior-cost);
    double *row=details+12*ix;
    row[0]=a;row[1]=b;row[2]=moves;row[3]=cost;row[4]=W;row[5]=slack;row[6]=C;
    row[7]=maxstep;row[8]=norm;row[9]=prior;row[10]=err;row[11]=fmax(stats[6*i+3],stats[6*j+3]);
    if(!(err<1.e-7*(1.+cost)))atomicAdd(bad,1);
}
