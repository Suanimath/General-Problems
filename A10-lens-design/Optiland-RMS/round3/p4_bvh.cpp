// Six-dimensional nearest neighbour in a tightly bounded volume hierarchy.
// The caller supplies a squared cutoff per query for the retained sublevel.
#include <cmath>
#include <algorithm>
#include <numeric>
#include <limits>
#include <vector>
#include <cstdint>
struct Point{double x[6];int id;};
struct Node{double lo[6],hi[6];int l,r;};
struct Vol{
 std::vector<Point> pts;
 std::vector<Node> nodes;
 int build(int l,int r){
    int b=nodes.size();nodes.emplace_back();
    Node n;
    for(int j=0;j<6;j++)n.lo[j]=n.hi[j]=pts[l].x[j];
    for(int i=l+1;i<r;i++)for(int j=0;j<6;j++){
        n.lo[j]=std::min(n.lo[j],pts[i].x[j]);
        n.hi[j]=std::max(n.hi[j],pts[i].x[j]);
    }
    if(r-l<=14){n.l=-l-1;n.r=r;}
    else{
        int j=0,m=(l+r)>>1;
        for(int k=1;k<6;k++)if(n.hi[k]-n.lo[k]>n.hi[j]-n.lo[j])j=k;
        std::nth_element(pts.begin()+l,pts.begin()+m,pts.begin()+r,[j](const Point&a,const Point&b){return a.x[j]<b.x[j];});
        n.l=build(l,m);n.r=build(m,r);
    }
    nodes[b]=n;
    return b;
 }
 Vol(int n,const double *x):pts(n){
    nodes.reserve(n/4+128);
    for(int i=0;i<n;i++){
       pts[i].id=i;
       for(int j=0;j<6;j++)pts[i].x[j]=x[6*i+j];
    }
    build(0,n);
 }
 inline static double bound(const Node&n,const double*x){
    double q=0.;
    for(int j=0;j<6;j++){
      double d=std::max(std::max(n.lo[j]-x[j],x[j]-n.hi[j]),0.);
      q+=d*d;
    }
    return q;
 }
 void visit(int k,const double*x,double&best,int&idx)const{
    auto &n=nodes[k];
    if(n.l<0){
       for(int i=-n.l-1;i<n.r;i++){
           const auto&p=pts[i];
           double d=0.;
           for(int j=0;j<6;j++){double u=p.x[j]-x[j];d+=u*u;}
           if(d<=best){best=d;idx=p.id;}
       }
       return;
    }
    int a=n.l,b=n.r;
    double u=bound(nodes[a],x),v=bound(nodes[b],x);
    if(u>v){std::swap(u,v);std::swap(a,b);}
    if(u<=best)visit(a,x,best,idx);
    if(v<=best)visit(b,x,best,idx);
 }
};
extern "C" void* p4new(int n,const double*x){return new Vol(n,x);}
extern "C" void p4free(Vol*t){delete t;}
extern "C" void p4query(const Vol*t,int n,const double*x,double*best,int*idx){
  for(int i=0;i<n;i++){
    idx[i]=-1;
    if(best[i]>=0.)t->visit(0,x+6*i,best[i],idx[i]);
  }
}

