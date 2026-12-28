// Branch on glass spectra after eliminating the unassigned continuous spectra.
// Stored costs all bound the current node from below on two Euclidean balls.
#include <cmath>
#include <vector>
#include <algorithm>
#include <cstdint>
using namespace std;
namespace {
constexpr int ND=19;
struct Scalar {
    double M[ND*ND];
    vector<double> z;
    double entry(int i,int j)const{return M[ND*i+j];}
    void init(const double*src,const double*pts,int n,int d){
        copy(src,src+ND*ND,M);
        z.resize(n);
        for(int i=0;i<n;i++){
            const double*h=pts+4*i;
            double a=0;
            for(int j=0;j<3;j++)for(int k=0;k<3;k++)a+=entry(3*d+j,3*d+k)*h[j]*h[k];
            z[i]=a;
        }
    }
    void shift(const double*x,int d,double*p)const{
        int m=d*3;
        double val=entry(18,18);
        for(int j=0;j<m;j++){
            double s=entry(j,18);
            for(int k=0;k<m;k++)s+=entry(j,k)*x[k];
            val+=x[j]*(s+entry(j,18));
        }
        p[3]=val;
        for(int k=0;k<3;k++){
            double s=entry(m+k,18);
            for(int j=0;j<m;j++)s+=entry(m+k,j)*x[j];
            p[k]=2*s;
        }
    }
};
struct Search {
    const double*glasses;
    int n,count,cap,found=0;
    int *out;
    int *sizes;
    double rm2;
    int64_t *visits;
    int64_t work=0,maximum;
    int ids[6];
    double x[ND]={};
    vector<Scalar> dual[6];
    bool hard=false;
    void init(const double*src){
        for(int d=0;d<6;d++){
            dual[d].resize(sizes[d]);
            for(auto &r:dual[d]){
                r.init(src,glasses+4*n*d,n,d);
                src+=ND*ND;
            }
        }
    }
    void visit(int d,double size){
        if(hard)return;
        if(work>maximum){hard=true;return;}
        const double*pts=glasses+4*n*d;
        int j=0;
        while(j<n && size+pts[4*j+3]<=rm2)j++;
        if(!j)return;
        visits[d*3]++;
        visits[d*3+1]+=j;
        work+=j;
        int chosen[1700],limit=j;
        double p[4];
        for(int i=0;i<j;i++)chosen[i]=i;
        for(const auto &r:dual[d]){
            r.shift(x,d,p);
            int k=0;
            for(int t=0;t<limit;t++){
                int i=chosen[t];
                const double*h=pts+4*i;
                if(r.z[i]+p[0]*h[0]+p[1]*h[1]+p[2]*h[2]+p[3]<=0.)chosen[k++]=i;
            }
            if(k==0)return;
            limit=k;
        }
        visits[d*3+2]+=limit;
        for(int t=0;t<limit;t++){
            int i=chosen[t];ids[d]=i;
            const double*h=pts+4*i;
            for(int k=0;k<3;k++)x[3*d+k]=h[k];
            if(d==5){
                if(found>=cap){hard=true;return;}
                copy(ids,ids+6,out+6*found++);
            }else visit(d+1,size+h[3]);
            if(hard)return;
        }
    }
};
}
extern "C" int q4ball(const double*points,int n,const double*pack,int*sizes,double rm2,int*ids,int cap,int64_t*vis,int64_t maxwork){
    if(n>1700)return -1;
    Search s;
    s.glasses=points;s.n=n;s.sizes=sizes;s.rm2=rm2;s.out=ids;s.cap=cap;s.visits=vis;s.maximum=maxwork;
    s.init(pack);
    s.visit(0,0.);
    return s.hard?(-s.found-1):s.found;
}
