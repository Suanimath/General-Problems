// Fixed-dimensional bounded Marquardt controller shared by all ray rules.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
extern "C" int trace5(int,const double*,const double*,const double*,int,double*,double*);
struct Rule {
    const double* nodes;
    const double* mass;
    const int32_t* ref;
    int32_t n;
    int32_t m;
};

namespace {
constexpr int P=5, L=256;
struct System {
    double H[P][P]={},g[P]={},f=0.;
};
template<bool grad>
bool evaluate(const double*x, const double*spec,const Rule&rule,System&out) {
    constexpr int k=grad?P+1:1;
    double y[(L+1)*2*k],geom[3];
    if(trace5(grad?1:0,x,spec,rule.nodes,rule.n,y,geom)!=0)return false;
    std::fill(y+rule.n*2*k,y+(rule.n+1)*2*k,0.);
    for(int i=0;i<rule.m;i++){
        const double w=rule.mass[i]*1.e4;
        for(int dim=0;dim<2;dim++){
            const double *a=y+(i*2+dim)*k,*b=y+(rule.ref[i]*2+dim)*k;
            double r=*a-*b;
            out.f+=w*r*r;
            if constexpr(grad) {
                double v[P];
                for(int j=0;j<P;j++)v[j]=a[j+1]-b[j+1];
                for(int j=0;j<P;j++){
                    double t=w*v[j];
                    out.g[j]+=t*r;
                    for(int h=0;h<=j;h++)out.H[j][h]+=t*v[h];
                }
            }
        }
    }
    if constexpr(grad){
        for(int i=0;i<P;i++)for(int j=i+1;j<P;j++)out.H[i][j]=out.H[j][i];
    }
    return std::isfinite(out.f);
}

bool chol(double A[P][P],double b[P],double x[P]){
    for(int i=0;i<P;i++){
        for(int j=0;j<=i;j++){
            double u=A[i][j];
            for(int k=0;k<j;k++)u-=A[i][k]*A[j][k];
            if(i==j){
                if(!(u>0.))return false;
                A[i][j]=std::sqrt(u);
            } else A[i][j]=u/A[j][j];
        }
    }
    for(int i=0;i<P;i++){
        double t=b[i];
        for(int j=0;j<i;j++)t-=A[i][j]*x[j];
        x[i]=t/A[i][i];
    }
    for(int i=P-1;i>=0;i--){
        double t=x[i];
        for(int j=i+1;j<P;j++)t-=A[j][i]*x[j];
        x[i]=t/A[i][i];
        if(!std::isfinite(x[i]))return false;
    }
    return true;
}

bool bound_step(const System&z,const double*x,double mu,double*d){
    double A[P][P],b[P],maxd=1.e-30;
    bool fixed[P];
    for(int i=0;i<P;i++){
        maxd=std::max(maxd,z.H[i][i]);
        fixed[i]=(x[i]<=-.1 && z.g[i]>0.)||(x[i]>=.1 && z.g[i]<0.);
        d[i]=0.;
    }
    for(int outer=0;outer<=P;outer++){
        for(int i=0;i<P;i++){
            b[i]=fixed[i]?d[i]:-z.g[i];
            for(int j=0;j<P;j++){
                if(!fixed[i]&&fixed[j])b[i]-=z.H[i][j]*d[j];
                A[i][j]=(fixed[i]||fixed[j])?0.:z.H[i][j];
            }
            if(fixed[i])A[i][i]=1.;
            else A[i][i]+=mu*(std::max(z.H[i][i],maxd*1.e-9)+1.e-30);
        }
        if(!chol(A,b,d))return false;
        bool ok=true;
        for(int i=0;i<P;i++)if(!fixed[i]&&std::abs(x[i]+d[i])>.1){
            d[i]=std::copysign(.1,x[i]+d[i])-x[i];
            fixed[i]=true;ok=false;
        }
        if(ok)return true;
    }
    return false;
}
} // namespace

// action[t] selects one rule. Budgets count nominal rays, including rejected
// trials and early exits. Final external verification is separate for every method.
// Diagnostics: per-step rows of 5 coordinates, rule, pre/post merit, mu,
// cumulative derivative and scalar rays, total trials and accepted count.
extern "C" int solve5(const double*start,const double*spec,const Rule*rules,int nr,
    const int32_t*action,int count,int budget_j,int budget_r,double mu,double rate,double floor,
    double*result,double*log){
    for(int i=0;i<nr;i++)if(rules[i].n>L || rules[i].m>rules[i].n || rules[i].m<1)return -1;
    double x[P];std::copy(start,start+P,x);
    int nj=0,nt=0,trials=0,steps=0,accepted=0,invalid=0;
    for(int t=0;t<count;t++){
        int a=action[t];
        if(a<0||a>=nr)return -2;
        const Rule&rule=rules[a];
        if(nj+rule.n>budget_j||nt+rule.n>budget_r)break;
        nj+=rule.n;steps++;
        System z;
        double initial_mu=mu;
        bool valid=evaluate<true>(x,spec,rule,z);
        double current=z.f;
        if(!valid){invalid++;current=std::numeric_limits<double>::infinity();}
        double nu=2.;
        for(int inner=0;valid&&inner<24 && nt+rule.n<=budget_r;inner++){
            double d[P],y[P];
            if(!bound_step(z,x,mu,d)){mu=std::min(mu*10.,1.e12);continue;}
            double size=0.,pred=0.;
            for(int i=0;i<P;i++){
                size=std::max(size,std::abs(d[i]));
                double s=2*z.g[i];
                for(int j=0;j<P;j++)s+=z.H[i][j]*d[j];
                pred-=s*d[i];
                y[i]=std::clamp(x[i]+d[i],-.1,.1);
            }
            if(size<1.e-14)break;
            System trial;
            nt+=rule.n;trials++;
            bool ok=evaluate<false>(y,spec,rule,trial);
            if(!ok)invalid++;
            if(ok && trial.f<z.f){
                double rho=pred>0?(z.f-trial.f)/pred:.5;
                double u=2*rho-1.;
                mu=std::clamp(mu*std::max(rate,1.-u*u*u),floor,1.e12);
                std::copy(y,y+P,x);
                current=trial.f;accepted++;
                break;
            }
            mu=std::min(1.e12,mu*nu);nu*=2.;
        }
        if(log){
            double *row=log+t*13;
            std::copy(x,x+P,row);
            row[5]=a; row[6]=valid?z.f:std::numeric_limits<double>::infinity();
            row[7]=current;row[8]=initial_mu;row[9]=nj;row[10]=nt;
            row[11]=trials;row[12]=accepted;
        }
    }
    std::copy(x,x+P,result);
    result[5]=nj;result[6]=nt;result[7]=steps;result[8]=trials;
    result[9]=accepted;result[10]=invalid;result[11]=mu;
    return 0;
}
