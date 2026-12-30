// Exact conditional minima of a six-variable pair potential on a short
// catalogue, i=0 reserved for unchanged. A row fixes the first three.
using C6I=long long;
__device__ __forceinline__ bool c6earlier(double x,int id,double y,int old){
    return x<y||(x==y&&id<old);
}
__device__ __forceinline__ void c6reduce(double &v,int &id){
    __shared__ double m[128];
    __shared__ int label[128];
    int t=threadIdx.x;
    m[t]=v; label[t]=id; __syncthreads();
    for(int k=64;k;k>>=1){
        if(t<k&&c6earlier(m[t+k],label[t+k],m[t],label[t])){
            m[t]=m[t+k];label[t]=label[t+k];
        }
        __syncthreads();
    }
    v=m[0];id=label[0];__syncthreads();
}
// Pair table is indexed by physical position first. Logic is shared by
// different quadratics. The diagonal already contains each unary term.
extern "C" __global__ void c6run(const double*pair,const int*order,C6I width,C6I offset,C6I need,
        double*best,int*arg){
    int n=width,k=blockIdx.x+offset,t=threadIdx.x;
    if(k>=n*n*n)return;
    int h[3]={k/(n*n),(k/n)%n,k%n};
    int left=need-(h[0]!=0)-(h[1]!=0)-(h[2]!=0);
    auto E=[=](int i,int j,int a,int b){return pair[((order[i]*6+order[j])*n+a)*n+b];};
    __shared__ double a[3][32];
    if(t<3*n){
        int j=t/n+3,u=t%n;
        a[j-3][u]=E(j,j,u,u)+E(0,j,h[0],u)+E(1,j,h[1],u)+E(2,j,h[2],u);
    }
    __syncthreads();
    double y=1.e86;int pos=-1;
    if(left<=3){
        int c34=(order[3]*6+order[4])*n*n,c35=(order[3]*6+order[5])*n*n,c45=(order[4]*6+order[5])*n*n;
        #pragma unroll 1
        for(int i=t;i<n*n*n;i+=128){
            int u=i/(n*n),v=(i/n)%n,w=i%n;
            double x=a[0][u]+a[1][v]+a[2][w]+pair[c34+u*n+v]+pair[c35+u*n+w]+pair[c45+v*n+w];
            if((u!=0)+(v!=0)+(w!=0)>=left&&c6earlier(x,i,y,pos)){y=x;pos=i;}
        }
    }
    c6reduce(y,pos);
    if(!t){
        for(int i=0;i<3;i++)for(int j=i;j<3;j++)y+=E(i,j,h[i],h[j]);
        best[k]=y;
        if(pos<0)return;
        for(int i=0;i<3;i++)arg[6*k+order[i]]=h[i];
        arg[6*k+order[3]]=pos/(n*n);arg[6*k+order[4]]=(pos/n)%n;arg[6*k+order[5]]=pos%n;
    }
}
extern "C" __global__ void c6prune(double*score,const int*arg,const int*ids,C6I width,C6I take,C6I dist,
        int*out,double*pred,int*index,int*err){
    int n=width,N=n*n*n;
    for(int i=0;i<take;i++){
        int k=-1;
        double v=1.e80;
        for(int j=threadIdx.x;j<N;j+=128)if(c6earlier(score[j],j,v,k)){v=score[j];k=j;}
        c6reduce(v,k);
        if(k<0||v>=1.e32){if(!threadIdx.x)*err=1;return;}
        if(!threadIdx.x){
           index[i]=k;pred[i]=v;
           for(int j=0;j<6;j++)out[6*i+j]=ids[j*n+arg[6*k+j]];
        }
        __syncthreads();
        for(int j=threadIdx.x;j<N;j+=128)if(score[j]<1.e32){
            int d=0;for(int h=0;h<6;h++)d+=(arg[6*j+h]!=arg[6*k+h]);
            if(d<dist)score[j]=1.e85;
        }
        __syncthreads();
    }
}
