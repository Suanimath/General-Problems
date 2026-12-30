// Nominate a restricted real catalogue for each physical position.
// All five positions can change simultaneously. Outside the selected
// support and after nonlinear correction there is no optimality claim.
KERNEL void wfProfile(const double*Q,double rho,double*out,double*diag){
   if(threadIdx.x)return;
   int u=blockIdx.x;
   int open[7]={0},other[24],np=0;
   for(int i=0;i<30;i++){
       if(i/6==u)open[1+i%6]=1+i;
       else other[np++]=1+i;
   }
   double a[24][31],scale[24],minp=1.e90;
   for(int i=0;i<24;i++)scale[i]=rsqrt(fmax(1.e-24,Q[32*other[i]]));
   for(int i=0;i<24;i++){
       for(int j=0;j<24;j++)a[i][j]=scale[i]*Q[31*other[i]+other[j]]*scale[j]+(i==j?rho:0.);
       for(int j=0;j<7;j++)a[i][24+j]=scale[i]*Q[31*other[i]+open[j]];
   }
   for(int i=0;i<24;i++){
       double p=a[i][i];minp=fmin(minp,p);
       if(!(p>1.e-14)){diag[u]=-1.;return;}
       for(int j=i;j<31;j++)a[i][j]/=p;
       for(int l=0;l<24;l++)if(l!=i){
           double h=a[l][i];
           for(int j=i;j<31;j++)a[l][j]=fma(-h,a[i][j],a[l][j]);
       }
   }
   diag[u]=minp;
   for(int i=0;i<7;i++)for(int j=0;j<7;j++){
       double x=Q[31*open[i]+open[j]];
       for(int h=0;h<24;h++)x=fma(-a[h][24+j]*scale[h],Q[31*open[i]+other[h]],x);
       out[49*u+7*i+j]=x;
   }
}
KERNEL void wfSupport(const double*Q,const double*P,const double*D,const int*ok,
       int n,int width,int*ids,double*feat){
    extern __shared__ double w[];
    int k=blockIdx.x,h=6*k+1,t=threadIdx.x;
    P+=49*k;
    for(int i=t;i<n;i+=128){
        const double*d=D+6*(k*n+i);
        double a=P[0],b=Q[0]+2.*inner6(Q+h,d),r=0.;
        for(int j=0;j<6;j++){
            a+=d[j]*(2.*P[1+j]+inner6(P+(j+1)*7+1,d));
            b+=d[j]*inner6(Q+(h+j)*31+h,d);
            r+=sq(d[j]*(j>=3?8.:1.));
        }
        w[i]=ok[i]?a:1.e90;
        w[n+i]=ok[i]?b:1.e90;
        w[2*n+i]=ok[i]?r:1.e90;
    }
    __syncthreads();
    for(int u=0;u<width;u++){
        int v=u%5,kind=v==0?2:v==1?1:0;
        int key=-1;double y=1.e80;
        for(int i=t;i<n;i+=128)if(w[kind*n+i]<y){y=w[kind*n+i];key=i;}
        c6reduce(y,key);
        if(!t){
           ids[k*width+u]=key;
           if(key>=0){
               for(int j=0;j<3;j++)w[j*n+key]=1.e90;
               for(int j=0;j<6;j++)feat[6*(k*width+u)+j]=D[6*(k*n+key)+j];
           }
        }
        __syncthreads();
    }
}
// Eikonal Gram in the exact six-dimensional coordinates of w6glass.cuh
DEV double wfB(int h,int pair){
   int p=(h-1)%6;
   if(!h)return 1.;
   return p==1?(pair==0?1.:pair==1?.7:.3)/50.:p==2?(pair==0?0.:pair==1?1.:-1.)/1350.:0.;
}
KERNEL void wfMetric(const double*G,const double*Q,double kappa,double*P,double*R){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=MS*MS)return;
    int a=t/MS,b=t%MS,i=a?1+slot((a-1)/6):0,j=b?1+slot((b-1)/6):0;
    double y=0.;
    for(int k=0;k<12;k++)y+=G[81*k+9*i+j]*wfB(a,k%3)*wfB(b,k%3);
    R[t]=y/12.;
    P[t]=Q[t]+kappa*R[t];
}
KERNEL void wfPair(const double*P,const double*f,int mask,int n,double*tab,int*cnt){
    int q=blockIdx.x,k=q/5,l=q%5,h=1+6*k,g=1+6*l;
    for(int p=threadIdx.x;p<n*n;p+=128){
        const double*x=f+6*(k*n+p/n),*y=f+6*(l*n+p%n);
        double v=0.;
        for(int j=0;j<6;j++)v=fma(x[j],inner6(P+(h+j)*31+g,y),v);
        double e=k==l?v+2.*inner6(P+h,x)+(k?0.:P[0]):2.*v;
        if(k==l&&p/n==p%n){
            bool changed=inner6(x,x)>1.e-18;
            cnt[k*n+p/n]=changed;
            if(!changed&&(mask&(1<<k)))e=1.e48;
        }
        tab[q*n*n+p]=e;
    }
}
KERNEL void wfSolve(const double*tab,const int*cnt,const int*order,int n,int k0,int minimum,double*score,int*arg){
    int k=blockIdx.x+k0,t=threadIdx.x;
    int d[]={k/(n*n),(k/n)%n,k%n};
    auto T=[=](int i,int j,int a,int b){return tab[((order[i]*5+order[j])*n+a)*n+b];};
    __shared__ double e[2][64];__shared__ int test[2][64];
    int want=minimum;
    for(int i=0;i<3;i++)want-=cnt[order[i]*n+d[i]];
    if(t<2*n){
        int i=t/n,j=t%n;
        e[i][j]=T(i+3,i+3,j,j)+T(0,i+3,d[0],j)+T(1,i+3,d[1],j)+T(2,i+3,d[2],j);
        test[i][j]=cnt[order[i+3]*n+j];
    }
    __syncthreads();
    int ix=-1;double v=1.e70;
    #pragma unroll 1
    for(int i=t;i<n*n;i+=128){
        int u=i/n,w=i%n;
        double x=e[0][u]+e[1][w]+T(3,4,u,w);
        if(test[0][u]+test[1][w]>=want&&c6earlier(x,i,v,ix)){v=x;ix=i;}
    }
    c6reduce(v,ix);
    if(!t){
        for(int i=0;i<3;i++)for(int j=i;j<3;j++)v+=T(i,j,d[i],d[j]);
        score[k]=v;
        for(int i=0;i<3;i++)arg[k*5+order[i]]=d[i];
        arg[k*5+order[3]]=ix/n;arg[k*5+order[4]]=ix%n;
    }
}
KERNEL void wfSelect(double*score,const int*arg,const int*ids,int n,int b,int distance,
     int*out,Pick*chosen,int*fail){
    int t=threadIdx.x;
    for(int k=0;k<b;k++){
        int ix=-1;double v=1.e40;
        for(int i=t;i<n*n*n;i+=128)if(score[i]<v){v=score[i];ix=i;}
        c6reduce(v,ix);
        if(ix<0){if(!t)*fail=1;return;}
        if(!t){
            chosen[k]={v,ix,0};
            for(int j=0;j<5;j++)out[5*k+j]=ids[n*j+arg[ix*5+j]];
        }
        __syncthreads();
        if(distance==1){
            if(!t)score[ix]=1.e75;
        }else for(int i=t;i<n*n*n;i+=128)if(score[i]<1.e35){
            int h=0;
            for(int j=0;j<5;j++)h+=arg[i*5+j]!=arg[ix*5+j];
            if(h<distance)score[i]=1.e75;
        }
        __syncthreads();
    }
}
KERNEL void wfReplay(const int*ids,const double*D,int n,const double*Q,const double*E,double a,
                   Pick*chosen,double*rec){
    int i=blockIdx.x;
    if(threadIdx.x)return;
    double x[31]={1.},m=0.,v=0.;
    for(int j=0;j<30;j++)x[1+j]=D[6*((j/6)*n+ids[5*i+j/6])+j%6];
    for(int j=0;j<31;j++){m=fma(x[j],mul31(Q+j*31,x),m);v=fma(x[j],mul31(E+j*31,x),v);}
    rec[3*i]=m;rec[3*i+1]=v;rec[3*i+2]=fabs(chosen[i].cost-m-a*v);
    chosen[i].cost=m;
}
