// Equivalent, single-thread implementations of five physical outputs.
// FFTW planning and geometry creation happen once per model, before timing.
// Use the Python implementation as the numerical specification.
#include <fftw3.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <limits>
#include <stdexcept>
#include <vector>
#include <memory>

namespace {
using C=std::complex<double>;
using std::vector;
constexpr double pi=3.14159265358979323846;
constexpr C I(0,1);

struct Plan {
    int n, rows, cells, modes;
    fftw_plan fwd, back;
    C *a;
    double *b;
    Plan(int size, int measure):n(size),rows(n/2+1),cells(n*n),modes(n*rows) {
        a=reinterpret_cast<C*>(fftw_alloc_complex(modes));
        b=fftw_alloc_real(cells);
        if(!a || !b) throw std::bad_alloc();
        unsigned flags=measure ? FFTW_MEASURE : FFTW_ESTIMATE;
        auto f=reinterpret_cast<fftw_complex*>(a);
        fwd=fftw_plan_dft_r2c_2d(n,n,b,f,flags);
        back=fftw_plan_dft_c2r_2d(n,n,f,b,flags);
        if (!fwd || !back) throw std::runtime_error("plan");
    }
    ~Plan() {
        fftw_destroy_plan(fwd);
        fftw_destroy_plan(back);
        fftw_free(a);
        fftw_free(b);
    }
    Plan(const Plan&)=delete;
    void clear(){ std::fill(a,a+modes,C()); }
    void inverse(double *target){
        fftw_execute_dft_c2r(back,reinterpret_cast<fftw_complex*>(a),target);
    }
    void forward(double *source){
        fftw_execute_dft_r2c(fwd,source,reinterpret_cast<fftw_complex*>(a));
    }
};

struct Arrays {
    vector<double*> data;
    Arrays(int count, int size){
        for (int i=0;i<count;++i) {
            data.push_back(fftw_alloc_real(size));
            if (!data.back()) throw std::bad_alloc();
        }
    }
    Arrays(const Arrays&)=delete;
    ~Arrays(){ for (auto ptr:data) fftw_free(ptr); }
    double* operator[](int i){return data[i];}
};

struct Grid {
    int n;
    vector<double> x,y,iq,g,profile;
    Grid(int size, int exponent):n(size){
        for(int j=0;j<n;++j) for(int l=0;l<=n/2;++l){
            double a=l,b=j>n/2 ? j-n:j;
            double q=a*a+b*b;
            x.push_back(a);
            y.push_back(b);
            iq.push_back(q>0?1/q:0);
            g.push_back(std::exp(-pi*pi*q*2/(3*n*n)));
            profile.push_back(std::pow(std::max(a,std::abs(b))/(n/2),exponent));
        }
    }
};

struct Model {
    int n, m, order;
    bool project;
    Plan small, big;
    Grid k;
    vector<int> to;
    vector<C> work;
    vector<vector<C>> output;
    Arrays buffer;
    Model(int n,int m,int order,bool project,int measure,int exponent):
        n(n),m(m),order(order),project(project),small(n,measure),big(m,measure),
        k(n,exponent),work(big.modes),output(5,vector<C>(small.modes)),
        buffer(5,big.cells) {
        for(int j=0;j<n;++j) for(int i=0;i<=n/2;++i){
            int l=(j<=n/2 ? j:j+m-n)*big.rows+i;
            to.push_back(l);
        }
    }
    virtual ~Model()=default;
    virtual void run(const C* w, double* out)=0;
    // Only crop the output. Both Nyquist lines are zero by definition.
    void truncate(Plan& p, int b, double sign, bool filter){
        auto& z=output[b];
        for(int j=0;j<small.modes;++j){
            C v=p.a[to[j]]*(sign/p.cells);
            if(filter) v*=k.g[j];
            z[j]=(sign>0 ? v:z[j]+v);
        }
        for(int j=0;j<n;++j) z[j*small.rows+n/2]=0;
        for(int l=0;l<=n/2;++l) z[n/2*small.rows+l]=0;
    }
    void finish(double *out){
        for(int l=0;l<5;++l) {
            std::copy(output[l].begin(),output[l].end(),small.a);
            small.inverse(small.b);
            std::copy(small.b,small.b+small.cells,out+l*small.cells);
        }
    }
};

struct NGM:Model {
    // Precompute unique derivative multipliers for the streamfunction.
    vector<vector<double>> symbols;
    vector<int> offset;
    Arrays fields;
    NGM(int n,int order,bool project,int measure):
        Model(n,project?3*n/2:n,order,project,measure,0),fields(2*(order+3),big.cells) {
        offset.resize(order+3);
        for(int r=2;r<=order+2;++r) {
            offset[r]=symbols.size();
            for(int l=0;l<=r;++l){
                vector<double> a(small.modes);
                for(int j=0;j<small.modes;++j)
                    a[j]=std::pow(k.x[j],r-l)*std::pow(k.y[j],l)*k.iq[j]*(r%4>=2?-1:1);
                symbols.push_back(std::move(a));
            }
        }
    }
    void deriv(const C* w,int r,int slot) {
        for(int l=0;l<=r;++l){
            if (project) big.clear();
            const auto& d=symbols[offset[r]+l];
            if (r%2) {
                for(int j=0;j<small.modes;++j) big.a[to[j]]=I*w[j]*d[j];
            } else {
                for(int j=0;j<small.modes;++j) big.a[to[j]]=w[j]*d[j];
            }
            big.inverse(fields[slot+l]);
        }
    }
    void run(const C* w,double* out) override {
        int cur=0,next=order+3;
        deriv(w,2,cur);
        double c=1.;
        for (int r=1;r<=order;++r) {
            deriv(w,r+2,next);
            c*=4*pi*pi/(3*n*n*r);
            double a=c;
            for(int j=0;j<=r;++j){
                const double *u=fields[cur+j+1], *v=fields[cur+j],
                    *b=fields[next+j], *d=fields[next+j+2];
                double *x=buffer[0], *y=buffer[1], *z=buffer[2],
                    *f=buffer[3], *h=buffer[4];
                if (r==1 && !j) {
                    for(int i=0;i<big.cells;++i){
                        const double wr=-(b[i]+d[i]), vv=-v[i], au=a*u[i], av=a*vv;
                        x[i]=au*u[i]; y[i]=au*vv; z[i]=av*vv;
                        f[i]=au*wr; h[i]=av*wr;
                    }
                } else {
                    for(int i=0;i<big.cells;++i){
                        const double wr=-(b[i]+d[i]), vv=-v[i], au=a*u[i], av=a*vv;
                        x[i]+=au*u[i]; y[i]+=au*vv; z[i]+=av*vv;
                        f[i]+=au*wr; h[i]+=av*wr;
                    }
                }
                a*=double(r-j)/(j+1);
            }
            std::swap(cur,next);
        }
        if(project) {
            for(int j=0;j<5;++j){
                big.forward(buffer[j]);
                truncate(big,j,1.,false);
            }
            finish(out);
        } else {
            for(int j=0;j<5;++j)
                std::copy(buffer[j],buffer[j]+small.cells,out+j*small.cells);
        }
    }
};

struct Band:Model {
    bool guard;
    double threshold,gain,mu,limit,scale;
    vector<double> ax,ay,curl,ux,uy,cx,cy;
    vector<int> high;
    Arrays cov;
    vector<C> raw;
    Band(int n,int m,int order,bool project,int measure,int exponent,
         double width,double power,double eps,double factor,double covariance,
         int guard,double radius2):
        Model(n,m,order,project,measure,exponent),guard(guard),threshold(eps),
        gain(factor),mu(covariance),limit(n*n*radius2/4),scale(covariance),
        ax(small.modes),ay(small.modes),curl(small.modes),
        ux(big.modes),uy(big.modes),cx(big.modes),cy(big.modes),
        cov(3,big.cells),raw(small.modes) {
        const int K=n/2;
        for(int j=0;j<small.modes;++j){
            double r=std::hypot(k.x[j],k.y[j]);
            double d=std::pow(r/K,power);
            ax[j]=k.x[j]*std::sqrt(k.iq[j])*d;
            ay[j]=k.y[j]*std::sqrt(k.iq[j])*d;
            curl[j]=d*r/K;
            if(order==-4) {
                const double a=2*(1-std::cos(2*pi*k.x[j]/m)*std::cos(2*pi*k.y[j]/m));
                ax[j]=(a>0 ? d/(std::sqrt(a)*k.g[j]) : 0.);
            }
            if(order==-3 || order==-4) k.g[j]/=std::sqrt(1+scale*std::min(1.,r*r/(K*K)));
        }
        for(int j=0;j<big.modes;++j){
            int i=j/big.rows,x=j%big.rows,y=i<=m/2?i:i-m;
            double q=x*x+y*y;
            ux[j]=q?y/q:0;
            uy[j]=q?-x/q:0;
            int r=std::max(x,std::abs(y));
            if (r>=K && r<width*K) {
                double f=1/(std::sqrt(q)*std::pow(std::sqrt(q)/K,power)*big.cells);
                cx[j]=x*f; cy[j]=y*f;
                if(order==-4) {
                    double a=2*(1-std::cos(2*pi*x/m)*std::cos(2*pi*y/m));
                    cx[j]=1/(std::sqrt(a)*std::pow(std::sqrt(q)/K,power)*big.cells);
                }
                high.push_back(j);
            }
        }
    }
    void lift(const vector<double>& factor,double *target,bool derivative){
        big.clear();
        if(derivative){
            for(int j=0;j<small.modes;++j) big.a[to[j]]=I*raw[j]*factor[j];
        } else {
            for(int j=0;j<small.modes;++j) big.a[to[j]]=raw[j]*factor[j];
        }
        big.inverse(target);
    }
    void fill_band() {
        const int s=big.cells;
        double* x=cov[0],*y=cov[1],*v=cov[2];
        lift(ax,x,true); lift(ay,y,true);
        if(mu) lift(curl,v,false);
        double sum=0;
        double* r=buffer[2];
        for(int i=0;i<s;++i){
            r[i]=x[i]*x[i]+y[i]*y[i];
            sum+=r[i];
        }
        if(!sum) return;
        double eps=threshold*sum/s;
        double aa=0;
        double *rx=buffer[0], *ry=buffer[1];
        for(int i=0;i<s;++i) {
            double a=eps/(eps+r[i]);
            rx[i]=x[i]*a; ry[i]=y[i]*a;
            aa+=a*a;
        }
        big.forward(rx);
        for(int j:high) work[j]=I*big.a[j]*cx[j];
        big.forward(ry);
        double scale=gain*s/aa;
        for(int j:high) work[j]=scale*(work[j]+I*big.a[j]*cy[j]);
    }
    void enforce(const C* w) {
        double e=0,z=0;
        for(int j=0;j<small.modes;++j){
            C rate=-I*(k.x[j]*output[3][j]+k.y[j]*output[4][j])/k.g[j];
            double p=(j%small.rows?2:1)*(raw[j].real()*rate.real()+raw[j].imag()*rate.imag());
            e+=p*k.iq[j]; z+=p;
        }
        if(z<=0 && limit*e<=z) return;
        double a=0,b=0;
        for(int j=0;j<small.modes;++j) {
            double p=(j%small.rows?2:1)*std::norm(raw[j])*k.profile[j];
            a+=p;
            b+=p*(k.x[j]*k.x[j]+k.y[j]*k.y[j]);
        }
        if(!b) return;
        double nu=std::max(z/b,(limit*e-z)/(limit*a-b));
        for(int j=0;j<small.modes;++j){
            double x=k.x[j], y=k.y[j];
            C visc=nu*k.profile[j]*w[j];
            C s=(2*x*y*k.iq[j])*visc;
            output[0][j]+=s;
            output[1][j]-=((x*x-y*y)*k.iq[j])*visc;
            output[2][j]-=s;
            output[3][j]-=I*x*visc;
            output[4][j]-=I*y*visc;
        }
    }
    // A cell gradient has both components at the same physical point.
    void fill_patch(const C* w) {
        big.clear();
        for(int j=0;j<small.modes;++j) big.a[to[j]]=ax[j]*w[j];
        double* a=buffer[0];
        big.inverse(a);
        double *u=buffer[1], *v=buffer[2], *r=buffer[3];
        double sum=0;
        for(int j=0;j<m;++j) {
            int t=j*m,p=(j?j-1:m-1)*m;
            for(int l=0;l<m;++l) {
                int h=l?l-1:m-1;
                double s1=a[p+h]-a[t+l], s2=a[p+l]-a[t+h];
                u[t+l]=s1;
                v[t+l]=s2;
                r[t+l]=.5*(s1*s1+s2*s2);
                sum+=r[t+l];
            }
        }
        if(!sum) return;
        const double eps=sum*threshold/big.cells;
        double aa=0;
        for(int j=0;j<big.cells;++j) {
            const double gate=eps/(eps+r[j]);
            u[j]*=gate;
            v[j]*=gate;
            aa+=gate*gate;
        }
        for(int j=0;j<m;++j) {
            int t=j*m,p=(j+1==m?0:j+1)*m;
            for(int l=0;l<m;++l) {
                int h=(l+1==m?0:l+1);
                a[t+l]=.5*(u[p+h]-u[t+l]+v[p+l]-v[t+h]);
            }
        }
        big.forward(a);
        double factor=-gain*big.cells/aa;
        for(int j:high) work[j]=factor*cx[j]*big.a[j];
    }
    double tail() {
        const double K=n/2;
        double last=0.,prev=0.,mass=0.;
        for(int j=0;j<small.modes;++j) {
            const double energy=std::norm(raw[j])*k.iq[j]*(j%small.rows ? 2.:1.);
            mass+=energy*curl[j]*curl[j];
            const double r=std::max(k.x[j],std::abs(k.y[j]));
            if(r>=7*K/8 && r<K) last+=energy;
            if(r>=6*K/8 && r<7*K/8) prev+=energy;
        }
        if(!last || !mass || !scale) return 0.;
        double t=last/mass;
        return std::min(.75,scale*t*t/std::max((prev-last)/mass,1./64));
    }
    void fields(Plan& p,bool extend,const C* input=nullptr){
        for(int j=0;j<3;++j) {
            if (extend) {
                if(j==2) std::copy(work.begin(),work.end(),p.a);
                else {
                    const auto& u=j==0 ? ux:uy;
                    for(int t=0;t<p.modes;++t) p.a[t]=I*work[t]*u[t];
                }
            } else {
                if(j==2) std::copy(input,input+p.modes,p.a);
                else {
                    for(int t=0;t<p.modes;++t)
                        p.a[t]=I*input[t]*((j==0?k.y[t]:-k.x[t])*k.iq[t]);
                }
            }
            p.inverse(buffer[j]);
        }
    }
    void products(Plan& p,bool add,bool include_cov,double* out=nullptr) {
        const int left[]={0,0,1,0,1},right[]={0,1,1,2,2};
        const double factor[]={2./n,-2./n,1};
        const int flip[]={1,0,2};
        for(int l=0;l<5;++l) {
            const int a=left[l],b=right[l];
            double *x=buffer[a], *y=buffer[b];
            if(out) {
                double *o=out+l*p.cells;
                for(int i=0;i<p.cells;++i) o[i]-=x[i]*y[i];
                continue;
            }
            if(include_cov) {
                double coefficient=mu*factor[a]*factor[b];
                double *u=cov[flip[a]], *v=cov[flip[b]];
                for(int i=0;i<p.cells;++i) p.b[i]=x[i]*y[i]+coefficient*u[i]*v[i];
            } else {
                for(int i=0;i<p.cells;++i) p.b[i]=x[i]*y[i];
            }
            p.forward(p.b);
            truncate(p,l,add?1.:-1.,add);
        }
    }
    void run(const C* w,double* out) override {
        std::fill(work.begin(),work.end(),C());
        if(order==0 || order==-3 || order==-4) {
            mu=0.;
            for(int j=0;j<small.modes;++j) work[to[j]]=w[j]/k.g[j];
            if(order==-4) fill_patch(w);
        } else {
            for(int j=0;j<small.modes;++j) work[to[j]]=raw[j]=w[j]/k.g[j];
            if(order==-2) mu=tail();
            fill_band();
        }
        fields(big,true);
        products(big,true,mu!=0);
        if(guard) enforce(w);
        if(project) {
            std::fill(work.begin(),work.end(),C());
            for(int j=0;j<small.modes;++j) work[to[j]]=w[j];
            fields(big,true);
            products(big,false,false);
            finish(out);
        } else {
            finish(out);
            fields(small,false,w);
            products(small,false,false,out);
        }
    }
};
} // namespace

extern "C" {
void* create(int n,int m,int order,int project,int measure,int exponent,
             double width,double power,double threshold,double gain,double mu,int guard,double r2) {
    try {
        if(n<8 || n%2 || m<n || m%2) return nullptr;
        if(order>0) return new NGM(n,order,project,measure);
        return new Band(n,m,order,project,measure,exponent,width,power,threshold,gain,mu,guard,r2);
    } catch(...) {return nullptr;}
}
void run(void* p,const C* w,double* out) { static_cast<Model*>(p)->run(w,out); }
void destroy(void* p) { delete static_cast<Model*>(p); }
}
