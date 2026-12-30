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
