// Branch and cut on glass spectra. Normalized one-sided cuts are exact
// halfspace distances in the current Schur metric.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
using namespace std;
namespace {
constexpr int Q=19,NMAX=1700;
struct Plane {
    double u[Q];
    vector<double> l;
    void init(const double*src,int p,const double*pts,int n){
        copy(src,src+Q,u); l.resize(n);
        for(int i=0;i<n;i++){
            const double* a=pts+4*i;
            l[i]=u[p]*a[0]+u[p+1]*a[1]+u[p+2]*a[2]+u[18];
        }
    }
    double shift(const double*x,int p)const{
        double t=0.;
        for(int j=0;j<p;j++) t+=x[j]*u[j];
        return t;
    }
};
struct Form {
    double M[Q*Q];
    vector<double> Z;
    vector<Plane> faces;
    void init(const double*src,int p,const double*pts,int n,int ncuts,const double*cuts){
        copy(src,src+Q*Q,M);Z.resize(n);
        faces.resize(ncuts);
        for(int k=0;k<ncuts;k++)faces[k].init(cuts+k*Q,p,pts,n);
        for(int i=0;i<n;i++){
            const double*a=pts+4*i;
            double t=0.;
            for(int j=0;j<3;j++)for(int k=0;k<3;k++)t+=a[j]*M[(j+p)*Q+k+p]*a[k];
            Z[i]=t;
        }
    }
    int apply(const double*x,int p,const double*pts,int*ids,int n)const{
        double b=M[18*Q+18],g[3];
        for(int j=0;j<p;j++){
            double t=2*M[j*Q+18]+x[j]*M[j*Q+j];
            for(int k=0;k<j;k++)t+=2*x[k]*M[j*Q+k];
            b+=t*x[j];
        }
        for(int j=0;j<3;j++){
            const double*row=M+(j+p)*Q;
            double t=row[18];
            for(int k=0;k<p;k++)t+=x[k]*row[k];
            g[j]=2*t;
        }
        int m=0;
        if(faces.empty()){
            for(int k=0;k<n;k++){
                int i=ids[k];const double*h=pts+4*i;
                if(Z[i]+g[0]*h[0]+g[1]*h[1]+g[2]*h[2]+b<=0.)ids[m++]=i;
            }
            return m;
        }
        double radius[NMAX];
        for(int k=0;k<n;k++){
            int i=ids[k];const double*h=pts+4*i;
            double q=Z[i]+g[0]*h[0]+g[1]*h[1]+g[2]*h[2]+b;
            if(q<=0.){ids[m]=i;radius[m++]=-sqrt(-q)-1.e-8;}
        }
        for(auto &f:faces){
            if(!m)return 0;
            double shift=f.shift(x,p);
            int kept=0;
            for(int k=0;k<m;k++){
                int i=ids[k];
                if(f.l[i]+shift>=radius[k]){ids[kept]=i;radius[kept++]=radius[k];}
            }
            m=kept;
        }
        return m;
    }
};
struct Search {
    const double*pts;
    int n,cap,found=0,*out;
    int choice[6];
    double x[Q]={};
    int64_t*counts,work=0,budget;
    double rm2;
    vector<Form> packet[6];
    bool stop=false;
    void visit(int d,double size){
        if(work>=budget){stop=true;return;}
        const double*pt=pts+d*4*n;
        int ids[NMAX];
        int lo=0,hi=n;
        while(lo<hi){int k=(lo+hi)/2;if(size+pt[4*k+3]<=rm2)lo=k+1;else hi=k;}
        if(!lo)return;
        for(int i=0;i<lo;i++)ids[i]=i;
        int remain=lo;
        counts[3*d]++;counts[3*d+1]+=lo;work+=lo;
        for(const auto&f:packet[d]){
            remain=f.apply(x,d*3,pt,ids,remain);
            if(!remain)return;
        }
        counts[3*d+2]+=remain;
        for(int k=0;k<remain;k++){
            int i=ids[k];choice[d]=i;
            if(d==5){
                if(found>=cap){stop=true;return;}
                copy(choice,choice+6,out+6*found++);
            }else{
                const double*h=pt+4*i;
                for(int j=0;j<3;j++)x[3*d+j]=h[j];
                visit(d+1,size+h[3]);
                if(stop)return;
            }
        }
    }
};
}
extern "C" int q4pivot(const double*pts,int n,const double*forms,const int*sizes,const double*planes,const int*numplanes,
                    double rm2,int*out,int cap,int64_t*counts,int64_t budget){
    if(n>NMAX)return -1;
    Search s;
    s.pts=pts;s.n=n;s.cap=cap;s.out=out;s.counts=counts;s.budget=budget;s.rm2=rm2;
    for(int d=0;d<6;d++){
        s.packet[d].resize(sizes[d]);
        for(auto&f:s.packet[d]){
            int num=*numplanes++;
            f.init(forms,d*3,pts+4*n*d,n,num,planes);
            forms+=Q*Q;planes+=Q*num;
        }
    }
    s.visit(0,0.);
    return s.stop?(-s.found-1):s.found;
}
