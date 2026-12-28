// Host adaptation of the true spherical ray/adjoint path in adjoint.cu.
// Build with q4_cpu.py build. The C++ template expands two marked blocks.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstring>
using std::sin; using std::cos; using std::fabs; using std::sqrt; using std::tan;
using std::max; using std::min;
#define D inline
// PREPARE
// RAYS
// Aperture geometry projects r^2 and group radii. Positive = slack.
static inline void mech0(const double *s,const double *rr,const double *cfg,double *dst){
    double r[12],ttl=0;
    for(int i=0;i<12;i+=2)r[i]=r[i+1]=sqrt(max(rr[i],rr[i+1]))*cfg[4]+cfg[5];
    for(int i=0;i<12;i++){
        const double c=s[i],d=s[12+i],R=i==11?r[i]:min(r[i],r[i+1]);
        auto sag=[R](double curv){return curv*R*R/(1+sqrt(max(.0001,1-curv*curv*R*R)));};
        ttl+=d;
        dst[3*i]=d-(i==11?10+cfg[3]:(i%2?cfg[2]:2+cfg[3]));
        dst[3*i+1]=i==11?1.:d-sag(c)+sag(s[i+1])-(i%2?cfg[2]:1+cfg[3]);
        dst[3*i+2]=.992-fabs(c)*r[i];
    }
    dst[36]=dst[37]=1;
    dst[38]=80-2*cfg[3]-ttl;
    dst[39]=.4999;
}
static inline int prepare0(const double*z,int mode,int dim,double*S,double*T,int R,const double*cfg){
    long double x[43],a[47*44],b[47*44];
    int fail=0;
    for(int i=0;i<dim;i++)x[i]=z[i];
    constexpr long double h=1.e-6L;
    for(int k=0;k<R;k++){
        prepare(k,h,x,nullptr,mode,1,43,R,a,nullptr,&fail,cfg[0],cfg[1]);
        if(k)prepare(k,-h,x,nullptr,mode,1,43,R,b,nullptr,&fail,cfg[0],cfg[1]);
    }
    if(fail)return 0;
    for(int i=0;i<47;i++)S[i]=a[i];
    for(int k=1;k<R;k++){
        T[k*45]=0;
        for(int i=0;i<44;i++)T[k*45+1+i]=double((a[47*k+i]-b[47*k+i])/(2*h));
    }
    return 1;
}
// dF evaluated in the physical map, then pulled back through prepare0.
extern "C" int q4raw(const double*x,const double*cfg,int mode,const double*nodes,int N,int it,int R,
                  double *raw,double*T,double*slack,double*rad,double*S){
    if(mode<6||!prepare0(x,mode,43,S,T,R,cfg))return 0;
    const int count=N*15,M=2*count+12;
    int bad=0,which[12];
    for(int i=0;i<count;i++){
        rays(i,S,nodes,1,R,N,mode,it,0,raw,rad,nullptr,&bad);
        if(bad)return 0;
    }
    for(int j=0;j<12;j++){
        double *a=rad+j*count;
        which[j]=int(std::max_element(a,a+count)-a);
        raw[count*2+j]=a[which[j]];
    }
    if(R>1){
        for(int i=0;i<12;i++){
            rays(i,S,nodes,1,R,N,mode,it,1,raw,rad,which,&bad);
            if(bad)return 0;
        }
    }
    mech0(S,raw+2*count,cfg,slack);
    return 1;
}
extern "C" void q4final(const double*cfg,const double*nodes,int N,int R,const double*S,const double*T,
                    const double*raw,double*res,double*slack){
    const int count=15*N,M=2*count+12,K=2*count+5;
    for(int j=0;j<R;j++){
        const double*q=raw+j*M;
        double *v=res+j*K;
        for(int f=0;f<5;f++){
            const double*u=q+f*6*N;
            double my=0;
            for(int i=0;i<3*N;i++)my+=u[2*i+1]*nodes[3*(i%N)+2]/3;
            int off=f*(6*N+1);
            for(int i=0;i<3*N;i++){
                const double w=1000*sqrt(nodes[3*(i%N)+2]/15);
                v[off+2*i]=w*u[2*i];
                v[off+2*i+1]=w*(u[2*i+1]-my);
            }
            v[off+6*N]=0.;
            if(f){
                const double target=cfg[0]*tan((f==1?7:f==2?10:f==3?12:14)*.017453292519943295);
                const double error=raw[f*6*N+2*N+1]/target-1.;
                if(fabs(error)>.0197)v[off+6*N]=1000*(j==0?(fabs(error)-.0197):(error>0?1:-1)*u[2*N+1]/target);
            }
        }
        if(j){
            const double* dp=T+j*45+1;
            double r[12],dr[12],total=0.;
            for(int i=0;i<12;i+=2){
                int a=2*count+i+(raw[2*count+i]<raw[2*count+i+1]);
                double v=sqrt(raw[a]);
                r[i]=r[i+1]=v*cfg[4]+cfg[5];
                dr[i]=dr[i+1]=.5*cfg[4]*q[a]/v;
            }
            double* out=slack+40*j;
            for(int i=0;i<12;i++){
                int b=(i==11||r[i]<=r[i+1])?i:i+1;
                double R=r[b],dR=dr[b];
                auto ds=[&](int m){
                    double c=S[m],e=sqrt(max(.0001,1-c*c*R*R));
                    return (c*R*dR+dp[m]*R*R/(1+e))/e;
                };
                out[3*i]=dp[12+i];
                out[3*i+1]=i==11?0.:dp[12+i]-ds(i)+ds(i+1);
                out[3*i+2]=-(S[i]>0?1:-1)*(dp[i]*r[i]+S[i]*dr[i]);
                total+=dp[12+i];
            }
            out[36]=out[37]=out[39]=0.;out[38]=-total;
        }
    }
}

// Solve min 1/2 lambda' S lambda + b' lambda over lambda>=0.
// The active submatrix is factored exactly at each entry/exit.
extern "C" int q4dual(const double*S,const double*b,double*mu,int n,double a){
    int p[88],m=0;
    double g[88],r[88],t[88],L[88][88];
    bool active[88]={};
    for(int i=0;i<n;i++)mu[i]=0;
    for(int sweep=0;sweep<96;sweep++){
        int enter=-1;double merit=1e-11;
        for(int i=0;i<n;i++)if(!active[i]){
            double q=b[i];
            for(int j=0;j<m;j++)q+=S[i*n+p[j]]*mu[p[j]];
            double score=-q/sqrt(S[i*n+i]+a);
            if(score>merit){enter=i;merit=score;}
        }
        if(enter==-1)return m;
        p[m++]=enter;active[enter]=true;
        while(m){
            for(int i=0;i<m;i++){
                g[i]=-b[p[i]];
                for(int j=0;j<=i;j++){
                    double q=S[p[i]*n+p[j]];
                    for(int l=0;l<j;l++)q-=L[i][l]*L[j][l];
                    if(j==i){
                        if(q+a<=0.)return -2;
                        L[i][j]=sqrt(q+a);
                        r[i]=g[i]/L[i][i];
                    }else{
                        L[i][j]=q/L[j][j];
                        g[i]-=L[i][j]*r[j];
                    }
                }
            }
            int leave=-1;double scale=1.;
            for(int i=m-1;i>=0;i--){
                double v=r[i];
                for(int j=i+1;j<m;j++)v-=L[j][i]*t[j];
                t[i]=v/L[i][i];
                if(t[i]<=0.){
                    double x=mu[p[i]]>0.?mu[p[i]]/(mu[p[i]]-t[i]):0.;
                    if(x<=scale){leave=i;scale=x;}
                }
            }
            for(int i=0;i<m;i++)mu[p[i]]=max(0.,mu[p[i]]+(t[i]-mu[p[i]])*scale);
            if(leave==-1)break;
            active[p[leave]]=false;mu[p[leave]]=0.;
            p[leave]=p[--m];
        }
    }
    return -1;
}
