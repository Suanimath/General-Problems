// DG09. Enumerate full Schott substitutions with a square-root lower bound.
// Six optical slots, exactly three tabulated index directions in each.
// Minimize ||R v + w||^2, R upper triangular, v a tuple of catalog offsets.
// Partial cost from finished rows bounds every prefix of as-yet-free slots.
#include <array>
#include <vector>
#include <cmath>
#include <limits>
#include <algorithm>
#include <cstdint>
namespace {
constexpr int G=6,N=18,M=120;
struct Result {
    double cost;
    std::array<int,G> ids;
    bool operator<(const Result& other) const{
        return cost==other.cost? ids<other.ids:cost<other.cost;
    }
};
struct Child {
    double cost;
    int id;
    bool operator<(const Child& a)const {return cost==a.cost?id<a.id:cost<a.cost;}
};
struct Tree {
    const double *R,*w,*v;
    const double *weights=nullptr;
    int n,top,limit,groups=0,leaves=0,tests=0;
    double bound=std::numeric_limits<double>::infinity();
    double unsearched=std::numeric_limits<double>::infinity();
    std::array<int,G> ids{};
    std::vector<Result> best;
    // D[i][k] = contribution to rows (3i,3i+1,3i+2) of option k.
    double D[G][3][M];
    double chain[N];
    Tree(const double* R_,const double* w_,const double* v_,int n_,int k_,int limit_):
         R(R_),w(w_),v(v_),n(n_),top(k_),limit(limit_) {
        best.reserve(top+1);
        for(int i=0;i<G;i++)
         for(int j=0;j<3;j++){
            const double* a=R+(3*i+j)*N+3*i;
            for(int k=0;k<n;k++){
                const double* b=v+(i*n+k)*3;
                D[i][j][k]=a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
            }
         }
    }
    void explore(int i,double tail){
        if(tail>bound)return;
        if(i<0){
            leaves++;
            Result p{tail,ids};
            best.insert(std::lower_bound(best.begin(),best.end(),p),p);
            if(int(best.size())>top)best.pop_back();
            if(int(best.size())==top)bound=best.back().cost;
            return;
        }
        if(groups>=limit){unsearched=std::min(unsearched,tail);return;}
        groups++;tests+=n;
        double u[3];
        for(int j=0;j<3;j++){
            const double* row=R+(3*i+j)*N;
            u[j]=w[3*i+j];
            for(int t=3*i+3;t<N;t++)u[j]+=row[t]*chain[t];
        }
        Child child[M];int m=0;
        for(int k=0;k<n;k++){
            double a=u[0]+D[i][0][k],b=u[1]+D[i][1][k],c=u[2]+D[i][2][k];
            double cost=tail+(a*a+b*b+c*c);
            if(weights)cost+=weights[i*n+k];
            if(cost<=bound)child[m++]={cost,k};
        }
        std::sort(child,child+m);
        for(int t=0;t<m;t++){
            if(child[t].cost>bound)break;
            int k=child[t].id;
            ids[i]=k;
            const double* p=v+(i*n+k)*3;
            std::copy(p,p+3,chain+3*i);
            explore(i-1,child[t].cost);
        }
    }
};
}
extern "C" int search_weighted(const double* wt,const double* R,const double* w,const double* v,
                     int n,int top,int maxgroups,double* costs,int* out,double* stats){
    if(n<1||n>M||top<1||top>256||maxgroups<6)return -1;
    Tree a(R,w,v,n,top,maxgroups);
    a.weights=wt;
    a.explore(G-1,0.);
    int k=0;
    for(const auto& x:a.best){
        costs[k]=x.cost;
        std::copy(x.ids.begin(),x.ids.end(),out+G*k);k++;
    }
    stats[0]=a.groups;stats[1]=a.tests;stats[2]=a.leaves;
    stats[3]=a.unsearched;stats[4]=a.bound;
    return k;
}

extern "C" int search_glasses(const double* R,const double* w,const double* v,
                     int n,int top,int maxgroups,double* costs,int* out,double* stats){
    return search_weighted(nullptr,R,w,v,n,top,maxgroups,costs,out,stats);
}
