// Device-only min-sum reparameterization and bounded search on a complete
// pair-interaction graph. Each slot's original glass is local entry 0.
// Packed edges are stored in both directions. n[i] <= stride, m <= 8.
struct O6Pick {double val;int id,pad;};
constexpr double O6INF=1.e45;
__device__ __forceinline__ double o6min(double v){
    __shared__ double tmp[8];
    int t=threadIdx.x;
    for(int i=16;i;i>>=1)v=fmin(v,__shfl_xor_sync(0xffffffff,v,i));
    if(!(t&31))tmp[t>>5]=v;
    __syncthreads();
    double u=(t&31)<(blockDim.x>>5)?tmp[t&31]:O6INF;
    for(int i=16;i;i>>=1)u=fmin(u,__shfl_xor_sync(0xffffffff,u,i));
    __syncthreads();
    return u;
}
#define O6PG int m,int stride,const int*n,const int*off,const double*edge
#define O6PGV m,stride,n,off,edge
#define O6PK extern "C" __global__
__device__ __forceinline__ double o6cost(O6PG,const double*h,int i,int j,int x,int y){
    int p=i*m+j,q=j*m+i;
    return edge[off[p]+x*n[j]+y]+h[p*stride+x]+h[q*stride+y];
}
// Replacing each incident row minimum and unary cost by their pointwise
// average maximizes the dual over this one star. No optimization tolerances.
O6PK void o6star(O6PG,const double*h,int i,double*rows){
    int x=blockIdx.x,j=blockIdx.y;
    if(x>=n[i]||j==i)return;
    double a=O6INF;
    for(int y=threadIdx.x;y<n[j];y+=blockDim.x)
       a=fmin(a,o6cost(O6PGV,h,i,j,x,y));
    a=o6min(a);
    if(!threadIdx.x)rows[j*stride+x]=a;
}
O6PK void o6average(int m,int stride,const int*n,int i,const double*rows,double*u,double*h){
    int x=threadIdx.x+blockDim.x*blockIdx.x;
    if(x>=n[i])return;
    double a=u[i*stride+x];
    for(int j=0;j<m;j++)if(j!=i)a+=rows[j*stride+x];
    a/=m;u[i*stride+x]=a;
    for(int j=0;j<m;j++)if(j!=i)h[(i*m+j)*stride+x]+=a-rows[j*stride+x];
}
// Pair minima are kept separately for (original/changed)^2. These 4
// cases make the cardinality bound valid even for forced multiple changes.
O6PK void o6rowfloor(O6PG,const double*h,double2*scratch){
    int x=blockIdx.x,p=blockIdx.y,i=p/m,j=p%m;
    if(i>=j||x>=n[i])return;
    double v=O6INF;
    for(int y=threadIdx.x+1;y<n[j];y+=blockDim.x)
        v=fmin(v,o6cost(O6PGV,h,i,j,x,y));
    v=o6min(v);
    if(!threadIdx.x)scratch[p*stride+x]=make_double2(o6cost(O6PGV,h,i,j,x,0),v);
}
O6PK void o6floor(int m,int stride,const int*n,const double2*scratch,const double*u,double*floor){
    int p=blockIdx.x,i=p/m,j=p%m;
    if(i>j)return;
    const double2*r=scratch+p*stride;
    double a=O6INF,b=O6INF;
    for(int x=1+threadIdx.x;x<n[i];x+=blockDim.x){
        a=fmin(a,i==j?u[i*stride+x]:r[x].x);
        if(i!=j)b=fmin(b,r[x].y);
    }
    a=o6min(a);b=o6min(b);
    if(!threadIdx.x){
        double*g=floor+4*p;
        g[0]=i==j?u[i*stride]:r[0].x;g[1]=i==j?a:r[0].y;g[2]=a;g[3]=b;
    }
}
O6PK void o6dual(int m,int low,int high,int must,const double*floor,double*bounds){
    int set=threadIdx.x,z=__popc(set);
    double c=0.;
    if(set>=(1<<m)||z<low||z>high||(set&must)!=must)c=O6INF;
    else for(int i=0;i<m;i++){
        int k=(set>>i)&1;
        c+=floor[4*(i*m+i)+k];
        for(int j=i+1;j<m;j++)c+=floor[4*(i*m+j)+2*k+((set>>j)&1)];
    }
    c=o6min(c);if(!threadIdx.x)*bounds=c;
}
// The assigned prefix absorbs all internal edges. Every remaining unary
// receives the exact interactions with this prefix, including messages.
O6PK void o6context(O6PG,const double*h,const double*u,int depth,const int*path,double*context){
    int x=threadIdx.x+blockDim.x*blockIdx.x,i=blockIdx.y+depth,b=blockIdx.z;
    if(x>=n[i])return;
    double v=u[i*stride+x];
    for(int j=0;j<depth;j++)v+=o6cost(O6PGV,h,i,j,x,path[b*m+j]);
    context[(b*m+i)*stride+x]=v;
}
O6PK void o6envelope(O6PG,const double*h,int depth,const double*context,double2*values){
    int x=blockIdx.x,i=depth,j=blockIdx.y+depth+1,b=blockIdx.z;
    if(x>=n[i])return;
    const double*q=context+(b*m+j)*stride;
    double v=O6INF;
    for(int y=1+threadIdx.x;y<n[j];y+=blockDim.x)
        v=fmin(v,q[y]+o6cost(O6PGV,h,i,j,x,y));
    v=o6min(v);
    if(!threadIdx.x)values[(b*m+j)*stride+x]=make_double2(
          q[0]+o6cost(O6PGV,h,i,j,x,0),v);
}
O6PK void o6bound(int m,int stride,const int*n,int depth,int low,int high,int must,const double*prefix,
           const int*path,const double*context,const double2*values,const double*floor,
           O6Pick*out,double*exact){
    int x=threadIdx.x+blockDim.x*blockIdx.x,b=blockIdx.y;
    if(x>=n[depth])return;
    int p=b*n[depth]+x,given=(x>0);
    for(int j=0;j<depth;j++)given+=path[b*m+j]>0;
    double e=prefix[b]+context[(b*m+depth)*stride+x];exact[p]=e;
    double best=O6INF;
    for(int mask=0;mask<(1<<(m-1-depth));mask++){
        int z=given+__popc(mask);if(z<low||z>high)continue;
        int set=mask<<(depth+1);
        if(((must>>depth)&1)&&!x)continue;
        if((must&set)!=(must&~((2<<depth)-1)))continue;
        double v=e;
        for(int i=depth+1;i<m;i++){
            int t=(set>>i)&1;
            double2 a=values[(b*m+i)*stride+x];
            v+=t?a.y:a.x;
            for(int j=i+1;j<m;j++)
                v+=floor[4*(i*m+j)+2*t+((set>>j)&1)];
        }
        best=fmin(best,v);
    }
    out[p]=O6Pick{best,p,0};
}
__device__ __forceinline__ bool o6first(O6Pick a,O6Pick b){
    return a.val<b.val||(a.val==b.val&&a.id<b.id);
}
// At each level the first omitted prefix certifies a lower bound for
// every branch that was lost at this level. Include it even on the last.
O6PK void o6merge(const O6Pick*in,int count,int take,O6Pick*out){
    __shared__ O6Pick a[512];int t=threadIdx.x;
    for(int k=t;k<512;k+=256){
        int p=512*blockIdx.x+k;
        a[k]=p<count?in[p]:O6Pick{O6INF,-1,0};
    }
    __syncthreads();
    for(int w=2;w<=512;w*=2)for(int q=w/2;q;q>>=1){
        int i=t+(t&~(q-1)),j=i+q;O6Pick x=a[i],y=a[j];
        if((i&w)?o6first(x,y):o6first(y,x)){a[i]=y;a[j]=x;}
        __syncthreads();
    }
    if(t<take)out[blockIdx.x*take+t]=a[t];
}
O6PK void o6gather(int m,int depth,const int*n,const O6Pick*sel,int limit,
        const int*old,const double*exact,int*path,double*prefix,int*good,double*stat){
    int t=threadIdx.x;
    O6Pick u=sel[t];
    if(t==0){stat[0]=u.val;stat[1]=sel[limit].val;}
    if(t>=limit||u.val>1.e35||u.id<0)return;
    int parent=u.id/n[depth];
    for(int i=0;i<depth;i++)path[t*m+i]=old[parent*m+i];
    path[t*m+depth]=u.id%n[depth];
    prefix[t]=exact[u.id];atomicAdd(good,1);
}
#undef O6PG
#undef O6PGV
#undef O6PK
