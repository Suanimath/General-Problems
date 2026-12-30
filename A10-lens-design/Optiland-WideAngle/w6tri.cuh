// The 5 x 6 spectral variables are attached to actual catalogue entries.
// Two of the five positions are fixed. The other three form a triangle of
// binary factors with exact unary allocations, so a dense min-plus product
// determines the best possible last glass at each first-two-glass pair.
KERNEL void triData(const double*Q,const int*order,const int*lock,const double*D,int n,
                  const int*ok,int outside,double*ref,double*solo,int*valid,double*report){
    int t=threadIdx.x+blockDim.x*blockIdx.x;
    double v[MS]={};v[0]=1.;
    for(int j=0;j<5;j++)if(lock[j]>=0)
        for(int k=0;k<6;k++)v[1+6*j+k]=D[6*(n*j+lock[j])+k];
    if(t==0){
        double u=0.;
        for(int l=0;l<MS;l++)u=fma(v[l],mul31(Q+l*MS,v),u);
        ref[0]=u;
        double d=0.;
        for(int j=1;j<MS;j++)d=fmax(d,fabs(v[j]));
        report[0]=d;report[1]=u;
        long long prod=1;
        for(int h=0;h<3;h++){
           int z=0;
           for(int i=0;i<n;i++){
              const double*e=D+(n*order[h]+i)*6;
              if(ok[i]&&(!outside||inner6(e,e)>1.e-18))z++;
           }
           report[2+h]=z;prod*=z;
        }
        report[5]=double(prod);
    }
    if(t>=3*n)return;
    int k=order[t/n],id=t%n,a=6*k+1;
    const double*e=D+6*(k*n+id);
    valid[t]=ok[id]&&(!outside||inner6(e,e)>1.e-18);
    double y=0.;
    for(int j=0;j<6;j++){
        const double*p=Q+(a+j)*MS;
        y=fma(e[j],2.*mul31(p,v)+inner6(p+a,e),y);
    }
    solo[t]=y;
}
KERNEL void triTable(const double*Q,const int*order,const double*D,int n,const double*ref,
                  const double*solo,const int*valid,double*E){
    int t=blockIdx.x*blockDim.x+threadIdx.x,h=blockIdx.y;
    if(t>=n*n)return;
    int i=t/n,j=t%n,u=h==2?1:0,v=h==0?1:2,a=order[u],b=order[v];
    double e=1.e35;
    if(valid[u*n+i]&&valid[v*n+j]){
       auto x=D+6*(a*n+i);auto y=D+6*(b*n+j);
       double d=0.;
       for(int l=0;l<6;l++)
           d=fma(x[l],inner6(Q+(6*a+1+l)*MS+6*b+1,y),d);
       e=2.*d+(h==0?ref[0]+solo[i]+solo[n+j]:h==1?solo[2*n+j]:0.);
    }
    E[h*n*n+t]=e;
}
KERNEL void triMin(const double*E,int n,int begin,Pick*out){
    // 16x16 resident tile, each entry is a pair (i,j).
    int t=threadIdx.x,r=t>>4,l=t&15,i=begin+blockIdx.y*16+r,j=blockIdx.x*16+l;
    double base=i<n&&j<n?E[i*n+j]:1.e35;
    double m=1.e35;int ix=-1;
    __shared__ double b[16][17],c[16][17];
    #pragma unroll 1
    for(int v=0;v<n;v+=16){
       int k=v+l,f=16*blockIdx.x+r;
       b[r][l]=i<n&&k<n?E[n*n+i*n+k]:1.e35;
       c[r][l]=f<n&&k<n?E[2*n*n+f*n+k]:1.e35;
       __syncthreads();
       #pragma unroll
       for(int a=0;a<16;a++){
           double z=b[r][a]+c[l][a];
           if(z<m){m=z;ix=v+a;}
       }
       __syncthreads();
    }
    if(i<n&&j<n)out[i*n+j]={base+m,i*n+j,ix};
}
DEV bool beforeTri(Pick x,Pick y){
   return x.cost<y.cost||(x.cost==y.cost&&(x.left<y.left||(x.left==y.left&&x.right<y.right)));
}
// Each list of 512 yields only its leading K. Any discarded entry already
// has K entries ahead of it in the same list. Equal energies use stable IDs.
KERNEL void triMerge(const Pick*src,int n,int keep,Pick*out){
    __shared__ Pick p[512];int t=threadIdx.x;
    for(int j=t;j<512;j+=256){
        int i=512*blockIdx.x+j;
        p[j]=i<n?src[i]:Pick{1.e90,0,0};
    }
    __syncthreads();
    for(int k=2;k<=512;k<<=1)for(int gap=k/2;gap;gap>>=1){
        int i=t+(t&~(gap-1)),j=i+gap;
        Pick a=p[i],b=p[j];
        if((i&k)?beforeTri(a,b):beforeTri(b,a)){p[i]=b;p[j]=a;}
        __syncthreads();
    }
    if(t<keep)out[blockIdx.x*keep+t]=p[t];
}
KERNEL void triFull(const Pick*gr,const double*E,int n,Pick*tab){
    int k=threadIdx.x+blockIdx.x*blockDim.x,b=blockIdx.y;
    if(k>=n)return;
    int u=gr[b].left,i=u/n,j=u%n;
    tab[b*n+k]={E[u]+(E[n*n+i*n+k]+E[2*n*n+j*n+k]),u,k};
}
KERNEL void triLabels(const int*order,const int*locks,const Pick*u,int n,int*ids,double*cost){
    int i=blockIdx.x;
    if(threadIdx.x)return;
    ids+=5*i;
    for(int j=0;j<5;j++)ids[j]=locks[j];
    ids[order[0]]=u[i].left/n;ids[order[1]]=u[i].left%n;ids[order[2]]=u[i].right;
    cost[i]=u[i].cost;
}
