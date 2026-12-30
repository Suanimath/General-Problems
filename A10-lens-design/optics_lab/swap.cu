// Appended to matrix.cuh. A candidate touches only the two outer powers
// and the short bridge between them. Cuts are identical for the entire tile.
struct Cut {Mat left, right, mid;};
extern "C" __global__ void bridge(const double* s,int i,int j,
        const Mat* pre,const Mat* post,Cut* cuts) {
    int w=threadIdx.x;
    if(w>=3)return;
    int k=j+1;
    Mat mid=eye();
    if(j>i+1) {
        mid=travel(s[6*(i+1)+1]/nd(s,i+1,w));
        for(int q=i+2;q<j;q++)
            mid=step(s[6*q],s[6*q+1],nd(s,q-1,w),nd(s,q,w))*mid;
    }
    cuts[w]={pre[3*i+w],post[3*(k+1)+w]*travel(s[6*k+1]/nd(s,k,w)),mid};
}
__device__ inline Mat gap(const double* s,int i,int j,int w,double m,double n,Mat mid) {
    Mat t=travel(s[6*i+1]/m);
    if(j==i)return t;
    if(j>i+1) {
        t=mid*power((nd(s,i+1,w)-m)*s[6*(i+1)])*t;
        m=nd(s,j-1,w);
    }
    // For a cemented pair there is just one shared refracting face.
    return step(s[6*j],s[6*j+1],m,n)*t;
}
__device__ inline bool same(const double* row,const double* other) {
    for(int w=0;w<6;w++) if(row[w]!=other[w])return false;
    return true;
}
__device__ inline int evaluate(const double* s,const double* old,int i,int j,
        const Cut* fix,const Mat* ref,const double* a,const double* b,
        int compensate,double bulk,double& score,double& c1,double& c2) {
    int k=j+1;
    if(same(a,old+6*i)||same(b,old+6*j))return 1;
    if((i && same(a,old+6*(i-1)))||same(b,old+6*k)||
        (j==i+1 && same(a,b))||
        (j>i+1 && (same(a,old+6*(i+1))||same(b,old+6*(j-1)))))return 2;
    c1=s[6*i]; c2=s[6*k];
    if(compensate) {
        const Cut& cut=fix[1];
        Mat r=cut.right, m=gap(s,i,j,1,a[1],b[1],cut.mid);
        double det=r.a*r.d-r.b*r.c;
        double x=cut.left.a,u=cut.left.c;
        double h=a[1]-nd(s,i-1,1),l=nd(s,k,1)-b[1];
        if(!(fabs(det)>.5&&fabs(m.b*x)>1.e-11&&fabs(h)>1.e-10&&fabs(l)>1.e-10))return 3;
        double y=(r.d*ref[1].a-r.b*ref[1].c)/det;
        double v=(r.a*ref[1].c-r.c*ref[1].a)/det;
        if(!(fabs(y)>1.e-11))return 3;
        double p=(m.a*x+m.b*u-y)/(m.b*x);
        c1=p/h;
        c2=(m.c*x+m.d*(u-p*x)-v)/(l*y);
    }
    if(!isfinite(c1)||!isfinite(c2))return 4;
    if(fabs(c1)*s[6*i+2]>=1. || fabs(c2)*s[6*k+2]>=1.)return 5;
    double cost=0.;
    for(int w=0;w<3;w++) {
        const Cut& cut=fix[w];
        Mat m=gap(s,i,j,w,a[w],b[w],cut.mid);
        Mat t=cut.right*power(c2*(nd(s,k,w)-b[w]))*m*
              power(c1*(a[w]-nd(s,i-1,w)))*cut.left;
        if(!finite4(t)||fabs(t.c)<=1.e-12||(w==1&&t.c>=0.))return 4;
        if(compensate&&w==1&&
          (fabs(t.a-ref[w].a)>1.e-10*(1.+fabs(ref[w].a))||
           fabs(t.c-ref[w].c)>1.e-11*(1.+fabs(ref[w].c))))return 6;
        double da=(t.a-ref[w].a)/(1.+fabs(ref[w].a));
        double db=(t.b-ref[w].b)/(1.+fabs(ref[w].b));
        double du=s[6*i+1]*(a[w+3]-old[6*i+w+3]);
        if(i!=j) du+=s[6*j+1]*(b[w+3]-old[6*j+w+3]);
        cost+=da*da+db*db+bulk*du*du;
    }
    if(!isfinite(cost))return 4;
    score=cost;
    return 0;
}
extern "C" __global__ void proposals(const double* s,const double* old,int i,int j,
        const Cut* fix,const Mat* ref,const double* cat,int count,int start,int nt,
        int compensate,const double* bulk,int* histogram,double* costs,int* ids,double* bends) {
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    if(u>=nt)return;
    int id=start+u, ai=i==j?id:id/count, bi=i==j?id:id%count;
    double cost=0.,c1=0.,c2=0.;
    int reason=evaluate(s,old,i,j,fix,ref,cat+6*ai,cat+6*bi,compensate,*bulk,cost,c1,c2);
    atomicAdd(histogram+reason,1);
    costs[u]=reason?__longlong_as_double(0x7ff0000000000000LL):cost;
    ids[u]=id;
    bends[2*u]=c1;
    bends[2*u+1]=c2;
}

// Keep the k smallest keys per 256-element block. Reapplying this to the
// concatenated winners preserves the global top k, including ties by ordinal.
struct Entry {double cost; int id; int where;};
__device__ inline bool less_entry(Entry a,Entry b) {
    return a.cost<b.cost||(a.cost==b.cost&&a.id<b.id);
}
extern "C" __global__ void select_k(const double* costs,const int* ids,const double* bends,
        int n,int keep,double* out,int* winners,double* surfaces) {
    __shared__ Entry tmp[256];
    int t=threadIdx.x,at=blockIdx.x*256+t;
    if(at<n)tmp[t]={costs[at],ids[at],at};
    else tmp[t]={__longlong_as_double(0x7ff0000000000000LL),2147483647,-1};
    __syncthreads();
    for(int span=2;span<=256;span*=2) {
        for(int d=span/2;d;d/=2) {
            int mate=t^d;
            if(mate>t) {
                Entry x=tmp[t],y=tmp[mate];
                if((t&span)?less_entry(x,y):less_entry(y,x)) {tmp[t]=y;tmp[mate]=x;}
            }
            __syncthreads();
        }
    }
    if(t<keep) {
        Entry x=tmp[t];
        int q=blockIdx.x*keep+t;
        out[q]=x.cost;
        winners[q]=x.id;
        surfaces[2*q]=x.where<0?0.:bends[2*x.where];
        surfaces[2*q+1]=x.where<0?0.:bends[2*x.where+1];
    }
}

// Catalog order is a stable tie-break. Compare all three indices AND all
// three bulk attenuation coefficients, so neutral density is not discarded.
extern "C" __global__ void canonical(const double *cat,int n,int *first) {
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    if(u>=n)return;
    int j=0;
    for(;j<u;j++)if(same(cat+6*u,cat+6*j))break;
    first[u]=j;
}
