// For each insert, profile the other 15 index components continuously.
// Evaluate the full physical 18-variable quadratic only after recruitment.
KERNEL void rcEnvelope(const double*Q,double price,double*M,double*diagnostics){
    int k=blockIdx.x;if(threadIdx.x)return;
    int keep[]={0,1+3*k,2+3*k,3+3*k},pos[15],t=0;
    for(int j=1;j<19;j++)if((j-1)/3!=k)pos[t++]=j;
    double A[15][19],scale[15],pivot=1.e30;
    for(int i=0;i<15;i++){
        int a=pos[i];
        scale[i]=1./sqrt(Q[a*20]+price*cprior(a,a));
    }
    for(int i=0;i<15;i++){
        int a=pos[i];
        for(int j=0;j<15;j++)A[i][j]=scale[i]*scale[j]*(Q[19*a+pos[j]]+price*cprior(a,pos[j]));
        for(int j=0;j<4;j++)A[i][15+j]=scale[i]*Q[19*a+keep[j]];
    }
    for(int i=0;i<15;i++){
        double d=A[i][i];
        if(!(d>1.e-14)){diagnostics[2*k]=-1.;return;}
        pivot=fmin(d,pivot);
        for(int j=i;j<19;j++)A[i][j]/=d;
        for(int j=0;j<15;j++)if(i!=j){
            double w=A[j][i];
            for(int h=i;h<19;h++)A[j][h]=fma(-w,A[i][h],A[j][h]);
        }
    }
    double check=0.;
    for(int i=0;i<4;i++)for(int j=0;j<4;j++){
        double x=Q[19*keep[i]+keep[j]];
        for(int h=0;h<15;h++)x=fma(-Q[19*keep[i]+pos[h]]*scale[h],A[h][15+j],x);
        M[16*k+4*i+j]=x;
    }
    for(int i=0;i<15;i++)for(int j=0;j<4;j++){
        double v=-Q[19*pos[i]+keep[j]];
        for(int h=0;h<15;h++)v=fma((Q[19*pos[i]+pos[h]]+price*cprior(pos[i],pos[h]))*scale[h],A[h][15+j],v);
        check=fmax(check,fabs(v)/(1.+fabs(Q[19*pos[i]+keep[j]])));
    }
    diagnostics[2*k]=pivot;diagnostics[2*k+1]=check;
}
KERNEL void rcInvite(const double*Q,const double*M,const double*v,const double*g,const int*use,I n,
         const double*base,I width,I style,double radius,int*ids,double*feat){
    int k=blockIdx.x,h=1+3*k,t=threadIdx.x;
    extern __shared__ double w[];
    M+=16*k;
    for(int j=t;j<n;j+=128){
        double u[4]={1.};
        bool orig=true;
        for(int r=0;r<3;r++){
            u[r+1]=g[3*j+r]-v[24+3*k+r];
            orig&=g[3*j+r]==base[24+3*k+r];
        }
        double r=matdist(u+1),a=0.,b=0.;
        for(int i=0;i<4;i++)for(int l=0;l<4;l++){
            int row=i?h+i-1:0,col=l?h+l-1:0;
            a=fma(u[i]*u[l],M[i*4+l],a);
            b=fma(u[i]*u[l],Q[row*19+col],b);
        }
        bool pass=use[j]&&(r<radius*radius||orig);
        w[j]=!pass?1.e90:orig?-1.e40:a;
        w[n+j]=!pass?1.e90:orig?-1.e40:b;
        w[2*n+j]=!pass?1.e90:orig?-1.e40:r;
    }
    __syncthreads();
    for(int m=0;m<width;m++){
        int kind=style==3?(m%4==1?2:m%4==2?1:0):style;
        double u=1.e80;int j=-1;
        for(int i=t;i<n;i+=128)if(w[n*kind+i]<u){u=w[n*kind+i];j=i;}
        c6reduce(u,j);
        if(!t){
            ids[k*width+m]=j;
            if(j>=0){
                for(int l=0;l<3;l++){
                   feat[(k*width+m)*3+l]=g[j*3+l]-v[24+k*3+l];
                   w[n*l+j]=1.e90;
                }
            }
        }
        __syncthreads();
    }
}
KERNEL void rcPairTable(const double*Q,const double*feat,I width,double*pair){
    int i=blockIdx.x,k=i/6,l=i%6,h=1+3*k,f=1+3*l,n=width;
    for(int j=threadIdx.x;j<n*n;j+=128){
        const double*a=feat+3*(k*n+j/n),*b=feat+3*(l*n+j%n);
        double p=0.;
        for(int r=0;r<3;r++)p=fma(a[r],cd3(Q+(h+r)*19+f,b),p);
        pair[n*n*i+j]=k==l?p+2.*cd3(Q+h,a)+(k?0.:Q[0]):2.*p;
    }
}
KERNEL void rcReplay(const double*Q,const double*v,const double*base,const double*g,
        const int*goals,const double*val,double*check){
    int t=blockIdx.x;
    double x[19]={1.};int mod=0;
    for(int j=0;j<6;j++){
        int l=goals[6*t+j];
        bool changed=false;
        for(int i=0;i<3;i++){
            x[j*3+i+1]=g[3*l+i]-v[24+j*3+i];
            changed|=g[3*l+i]!=base[24+j*3+i];
        }
        mod+=changed;
    }
    double a=0.;
    for(int l=0;l<19;l++)a=fma(x[l],cd19(Q+19*l,x),a);
    check[3*t]=a/625.;check[3*t+1]=fabs(a-val[t]);check[3*t+2]=mod;
}
