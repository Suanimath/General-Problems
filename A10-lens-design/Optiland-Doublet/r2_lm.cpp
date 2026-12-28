// Single-thread portable candidate retuning used when the GPU queue is unavailable.
#include <algorithm>
#include "model.cpp"
namespace {
const int K=17;
constexpr int M=18*72;
double merit(const double*y,int m,double mu){
    double t=0.;
    for(int j=0;j<m;j++) t+=y[j]*y[j];
    for(int j=m;j<m+K;j++)if(y[j]>0.)t+=mu*mu*y[j]*y[j];
    return isfinite(t)?t:1.e40;
}
bool chol(double H[9][9], double g[9],int dim) {
    for(int i=0;i<dim;i++) {
        for(int j=0;j<=i;j++){
            double h=H[i][j];
            for(int k=0;k<j;k++)h-=H[i][k]*H[j][k];
            if(j<i)H[i][j]=h/H[j][j];
            else if(h>0.)H[i][i]=sqrt(h);
            else return false;
        }
        for(int j=0;j<i;j++)g[i]-=g[j]*H[i][j];
        g[i]/=H[i][i];
    }
    for(int i=dim-1;i>=0;i--){
        for(int j=dim-1;j>i;j--)g[i]-=g[j]*H[j][i];
        g[i]/=H[i][i];
    }
    return true;
}
double lm(double*z,const double*glass,int s,const double*P,int N,int iter,
       int steps,double mu,double eps,double limit){
    double y[M+K],d[9][M+K],v[M+K],diagonal[]={1.,1.,1.,.32,1.,.32,1.,2.,.025};
    int dim=0,Q[9],m=N*18;
    bool bond=(s>=5&&s<=8)||s>=15;
    for(int j=0;j<9;j++)
        if((s==4||j!=7)&&(!bond||(j!=2&&j!=4)))Q[dim++]=j;
    if(N>72||!calc(z,glass,P,N,s,iter,y,nullptr,eps))return 1.e8;
    double cur=merit(y,m,mu);
    if(cur>limit*limit*1.e-6)return sqrt(cur)*1.e3;
    double lam=1.e-6,h=1.e-6;
    int rejects=0;
    for(int j=0;j<steps;j++){
        double A[9][9]={},b[9]={};
        for(int a=0;a<dim;a++){
            double zp[9];copy(z,z+9,zp);zp[Q[a]]+=h;
            if(!calc(zp,glass,P,N,s,iter,d[a],nullptr,eps))return sqrt(cur)*1.e3;
            for(int l=0;l<m+K;l++)d[a][l]=(d[a][l]-y[l])/h;
            double v=0.;for(int l=0;l<m;l++)v-=y[l]*d[a][l];b[a]=v;
            for(int k=0;k<=a;k++){
                v=0.;for(int l=0;l<m;l++)v+=d[a][l]*d[k][l];
                A[a][k]=v;
            }
        }
        bool success=false;
        for(int attempt=0;attempt<6;attempt++){
            double step[9]={},H[9][9],g[9];
            int last=-1;
            for(int rep=0;rep<6;rep++){
                for(int a=0;a<dim;a++){
                    g[a]=b[a];
                    for(int k=0;k<=a;k++)H[a][k]=A[a][k];
                    H[a][a]+=lam*diagonal[Q[a]];
                }
                int active=0;
                for(int l=m;l<m+K;l++){
                    double u=y[l];
                    for(int a=0;a<dim;a++)u+=d[a][l]*step[a];
                    if(u>0.){
                        active|=1<<(l-m);
                        for(int a=0;a<dim;a++){
                            g[a]-=mu*mu*d[a][l]*y[l];
                            for(int k=0;k<=a;k++)H[a][k]+=mu*mu*d[a][l]*d[k][l];
                        }
                    }
                }
                if(last==active)break;
                last=active;
                if(!chol(H,g,dim))break;
                copy(g,g+dim,step);
            }
            double trial[9];copy(z,z+9,trial);
            for(int a=0;a<dim;a++)trial[Q[a]]+=step[a];
            trial[8]=fmin(1.-eps,fmax(-1.+eps,trial[8]));
            if(s==4)trial[7]=fmin(.999999,fmax(.000001,trial[7]));
            if(calc(trial,glass,P,N,s,iter,v,nullptr,eps)){
                double x=merit(v,m,mu);
                if(x<cur){
                    copy(trial,trial+9,z);copy(v,v+m+K,y);
                    if(cur-x<1.e-19)return sqrt(x)*1.e3;
                    cur=x;lam=fmax(lam*.35,1.e-14);success=true;break;
                }
            }
            lam=fmin(.3,lam*5.);
        }
        if(!success){if(++rejects>=2)break;}else rejects=0;
    }
    return sqrt(cur)*1.e3;
}
}
extern "C" void refine_all(int B,double*z,const double*glass,const int*slot,
 const double*P,int N,int iter,int steps,double mu,double eps,double limit,double *scores) {
    for(int j=0;j<B;j++)scores[j]=lm(z+9*j,glass+6*j,slot[j],P,N,iter,steps,mu,eps,limit);
}
