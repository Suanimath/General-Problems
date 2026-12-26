// Case 1, [y,x] normalized rFFT, [0,2pi)^2. See PLAN.md.
// This code consumes filtered vorticity only. All scores live in Python.
#include <fftw3.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
using C = std::complex<double>;
using Spectrum = std::vector<C>;
using Real = std::vector<double>;
constexpr double pi = 3.14159265358979323846;
constexpr double viscosity = 1./20000, drag = .1;

inline C rotate(C z) { return {-z.imag(),z.real()}; }
inline double inner(C a,C b) { return a.real()*b.real()+a.imag()*b.imag(); }

struct Transforms {
    const int n, row, count, dofs;
    const double inv_size;
    C* modes;
    std::vector<double*> work;
    fftw_plan fwd, back;

    Transforms(int size,int nf): n(size),row(n/2+1),count(n*n),dofs(n*row),inv_size(1./count) {
        auto p=fftw_alloc_complex(dofs);
        if (!p) throw std::bad_alloc();
        modes=reinterpret_cast<C*>(p);
        for(int j=0;j<nf;++j) {
            work.push_back(fftw_alloc_real(count));
            if (!work.back()) throw std::bad_alloc();
        }
        fwd=fftw_plan_dft_r2c_2d(n,n,work[0],p,FFTW_ESTIMATE);
        back=fftw_plan_dft_c2r_2d(n,n,p,work[0],FFTW_ESTIMATE);
        if (!fwd || !back) throw std::runtime_error("FFTW plan creation failed");
    }
    ~Transforms() {
        fftw_destroy_plan(fwd);
        fftw_destroy_plan(back);
        for (auto p:work) fftw_free(p);
        fftw_free(modes);
    }
    Transforms(const Transforms&)=delete;
    void clear() { std::fill_n(modes,dofs,C()); }
    void inverse(double* out) {
        fftw_execute_dft_c2r(back,reinterpret_cast<fftw_complex*>(modes),out);
    }
    void forward(double* in) {
        fftw_execute_dft_r2c(fwd,in,reinterpret_cast<fftw_complex*>(modes));
    }
    int idx(int y,int x) const { return (y<0 ? y+n:y)*row+x; }
};

struct Geometry {
    int n,h,row,nc;
    double spacing2;
    Real q,iq,g,multiplicity;
    std::vector<int> x,y;
    explicit Geometry(int size):n(size),h(n/2),row(h+1),nc(n*row),
        spacing2(4*pi*pi/(3*n*n)),q(nc),iq(nc),g(nc),multiplicity(nc),x(nc),y(nc) {
        for(int j=0;j<nc;++j) {
            int a=j%row, b=j/row;
            if(b>h) b-=n;
            x[j]=a;
            y[j]=b;
            q[j]=a*a+b*b;
            iq[j]=q[j]>0 ? 1/q[j]:0;
            g[j]=std::exp(-.5*spacing2*q[j]);
            multiplicity[j]=a>0 ? 2.:1.;
        }
    }
    std::array<double,2> moments(const C* w) const {
        double en=0,ze=0;
        for(int j=0;j<nc;++j) {
            double z=multiplicity[j]*std::norm(w[j]);
            en+=z*iq[j];
            ze+=z;
        }
        return {en,ze};
    }
};

// Derivative of streamfunction or vorticity, powers in decreasing x order.
struct Multiplier {
    Real value;
    bool imag;
    double* physical;
    Multiplier(const Geometry& g,int r,int l,bool psi,double *out):
        value(g.nc),imag(r%2),physical(out) {
        const double sign=r%4>=2 ? -1.:1.;
        for(int j=0;j<g.nc;++j)
            value[j]=sign*std::pow(g.x[j],r-l)*std::pow(g.y[j],l)*(psi?g.iq[j]:1.);
    }
    void apply(const C* w,Transforms& tr,const Geometry& g) const {
        tr.clear();
        for(int y=1-g.h;y<g.h;++y) {
            int i=(y<0 ? y+g.n:y)*g.row;
            C* d=tr.modes+tr.idx(y,0);
            if(imag) {
                for(int x=0;x<g.h;++x) d[x]=rotate(w[i+x])*value[i+x];
            } else {
                for(int x=0;x<g.h;++x) d[x]=w[i+x]*value[i+x];
            }
        }
        tr.inverse(physical);
    }
};

struct Laplacian {
    double *out,*first,*second;
};
struct Wedge {
    double *u,*v,*p,*q;
    double factor;
    void product(double *dst,int size,bool first) const {
        if(first) {
            for(int i=0;i<size;++i) dst[i]=factor*(u[i]*q[i]-v[i]*p[i]);
        } else {
            for(int i=0;i<size;++i) dst[i]+=factor*(u[i]*q[i]-v[i]*p[i]);
        }
    }
};

struct Jacobian {
    const Geometry& g;
    int order;
    Transforms tr;
    std::vector<Multiplier> inv;
    std::vector<Laplacian> reused;
    std::vector<Wedge> terms;
    Jacobian(const Geometry& geometry,int max_order):
        g(geometry),order(max_order),tr(g.n*3/2,(order+1)*(order+4)+1) {
        double *psi[5][5]={},*omega[5][5]={};
        int t=1;
        for(int r=1;r<=order+1;++r) {
            for(int j=0;j<=r;++j) {
                psi[r][j]=tr.work.at(t++);
                inv.emplace_back(g,r,j,true,psi[r][j]);
            }
        }
        double leading=1.;
        for(int r=1;r<=order+1;++r) {
            for(int j=0;j<=r;++j) {
                double* target=omega[r][j]=tr.work.at(t++);
                if(r+2<=order+1) reused.push_back({target,psi[r+2][j],psi[r+2][j+2]});
                else inv.emplace_back(g,r,j,false,target);
            }
            double c=leading;
            for(int j=0;j<r;++j) {
                terms.push_back({psi[r][j],psi[r][j+1],omega[r][j],omega[r][j+1],c});
                c*=double(r-1-j)/(j+1);
            }
            leading*=g.spacing2/r;
        }
    }
    void crop(C* dst) {
        tr.forward(tr.work[0]);
        std::fill_n(dst,g.nc,C());
        for(int y=1-g.h;y<g.h;++y) {
            const auto a=tr.modes+tr.idx(y,0);
            C* b=dst+(y<0 ? y+g.n:y)*g.row;
            for(int x=0;x<g.h;++x) b[x]=a[x]*tr.inv_size;
        }
        dst[0]=0;
    }
    void eval(const C* w,C* adv,C* sgs) {
        for(auto& op:inv) op.apply(w,tr,g);
        for(auto& d:reused)
            for(int i=0;i<tr.count;++i) d.out[i]=-(d.first[i]+d.second[i]);
        terms.front().product(tr.work[0],tr.count,true);
        crop(adv);
        if(order) {
            for(size_t k=1;k<terms.size();++k)
                terms[k].product(tr.work[0],tr.count,k==1);
            crop(sgs);
        }
    }
};

struct RingMode {
    int idx;
    double dx,dy;
};

struct Band {
    const Geometry& g;
    Transforms tr;
    std::vector<int> offset;
    Spectrum raw,mixed;
    std::vector<RingMode> shell;
    Real ax,ay,vx,vy,profile,weight;
    Real gx,gy,px,py;
    double last_mu=0,last_nu=0;
    explicit Band(const Geometry& geom):
        g(geom),tr(25*g.n/16,8),offset(g.nc),raw(g.nc),mixed(tr.dofs),
        ax(g.nc),ay(g.nc),vx(g.nc),vy(g.nc),profile(g.nc),weight(g.nc),
        gx(tr.dofs),gy(tr.dofs),px(tr.dofs),py(tr.dofs) {
        for(int j=0;j<g.nc;++j) {
            double k=std::sqrt(g.q[j])/g.h;
            double d=std::pow(k,1.5);
            double f=d*std::sqrt(g.iq[j]);
            ax[j]=g.x[j]*f;
            ay[j]=g.y[j]*f;
            vx[j]=g.x[j]*(d*k);
            vy[j]=g.y[j]*(d*k);
            offset[j]=tr.idx(g.y[j],g.x[j]);
            weight[j]=(k*d)*(k*d);
            double r=double(std::max(g.x[j],std::abs(g.y[j])))/g.h;
            profile[j]=(r*r)*(r*r);
        }
        for(int j=0;j<tr.dofs;++j) {
            int x=j%tr.row, y=j/tr.row;
            if(y>tr.n/2) y-=tr.n;
            double q=x*x+y*y;
            if(!q) continue;
            gx[j]=x;
            gy[j]=y;
            px[j]=x/q;
            py[j]=y/q;
            int r=std::max(x,std::abs(y));
            if(r>=g.h && r<g.h+g.h/16) {
                double f=tr.inv_size/(std::sqrt(q)*std::pow(std::sqrt(q)/g.h,1.5));
                shell.push_back({j,x*f,y*f});
            }
        }
    }
    void visible(const C* w) {
        double h6=0,h7=0,mass=0;
        std::fill(mixed.begin(),mixed.end(),C());
        for(int j=0;j<g.nc;++j) {
            mixed[offset[j]]=raw[j]=w[j]/g.g[j];
            double e=g.multiplicity[j]*std::norm(raw[j])*g.iq[j];
            mass+=e*weight[j];
            int r=std::max(g.x[j],std::abs(g.y[j]));
            if(r>=7*g.h/8 && r<g.h) h7+=e;
            if(r>=6*g.h/8 && r<7*g.h/8) h6+=e;
        }
        if(mass>0 && h7>0) {
            const double u=h7/mass;
            last_mu=std::min(.75,1.75*u*u/std::max((h6-h7)/mass,1./64));
        } else last_mu=0;
    }
    void small_gradient(const Real& multiplier,double* out) {
        tr.clear();
        for(int j=0;j<g.nc;++j) tr.modes[offset[j]]=rotate(raw[j])*multiplier[j];
        tr.inverse(out);
    }
    void large_gradient(const Real& multiplier,double* out) {
        for(int j=0;j<tr.dofs;++j) tr.modes[j]=rotate(mixed[j])*multiplier[j];
        tr.inverse(out);
    }
    void advance_ring() {
        double *x=tr.work[0],*y=tr.work[1],*r=tr.work[2],*tx=tr.work[3],*ty=tr.work[4];
        small_gradient(ax,x);
        small_gradient(ay,y);
        double sum=0;
        for(int j=0;j<tr.count;++j) {
            r[j]=x[j]*x[j]+y[j]*y[j];
            sum+=r[j];
        }
        if(sum==0) return;
        const double eps=sum/(16*tr.count);
        double denom=0;
        for(int j=0;j<tr.count;++j) {
            double gate=eps/(eps+r[j]);
            denom+=gate*gate;
            tx[j]=gate*x[j];
            ty[j]=gate*y[j];
        }
        tr.forward(tx);
        for(const auto& b:shell) mixed[b.idx]=rotate(tr.modes[b.idx])*b.dx;
        tr.forward(ty);
        const double gain=1.5*tr.count/denom;
        for(const auto& b:shell)
            mixed[b.idx]=gain*(mixed[b.idx]+rotate(tr.modes[b.idx])*b.dy);
    }
    void combined_rhs(C* total) {
        double *x=tr.work[0],*y=tr.work[1],*v0=tr.work[2],*v1=tr.work[3];
        double *p=tr.work[4],*q=tr.work[5],*u=tr.work[6],*v=tr.work[7];
        // x,y from the gate already equal K times the gradient of psi_V.
        small_gradient(vx,v0);
        small_gradient(vy,v1);
        large_gradient(px,p);
        large_gradient(py,q);
        large_gradient(gx,u);
        large_gradient(gy,v);
        const double c=last_mu/g.h;
        for(int j=0;j<tr.count;++j) {
            p[j]=(p[j]*v[j]-q[j]*u[j])+c*(x[j]*v1[j]-y[j]*v0[j]);
        }
        tr.forward(p);
        for(int j=0;j<g.nc;++j) {
            total[j]=(g.x[j]<g.h && std::abs(g.y[j])<g.h) ?
                tr.modes[offset[j]]*tr.inv_size:C();
        }
        total[0]=0;
    }
    void guard(C* value,const C* adv) {
        const double limit=4*g.h*g.h;
        double e=0,z=0,a=0,b=0;
        for(int j=0;j<g.nc;++j) {
            const double w=g.multiplicity[j];
            double p=w*inner(raw[j],value[j]);
            double h=w*profile[j]*std::norm(raw[j]);
            e+=g.iq[j]*p;
            z+=p;
            a+=h;
            b+=g.q[j]*h;
        }
        last_nu=b>0 ? std::max({0.,z/b,(limit*e-z)/(limit*a-b)}):0.;
        for(int j=0;j<g.nc;++j) {
            value[j]=(value[j]-last_nu*g.q[j]*profile[j]*raw[j])*g.g[j]-adv[j];
        }
    }
    void eval(const C* w,const C* adv,C* sgs) {
        visible(w);
        advance_ring();
        combined_rhs(sgs);
        guard(sgs,adv);
    }
};

struct Engine {
    Geometry g;
    int kind;
    Jacobian coarse;
    std::unique_ptr<Band> band;
    Spectrum w,old,adv,sgs,raw;
    Real lhs,rhs;
    Engine(int n,int mode):g(n),kind(mode),coarse(g,mode>0?mode:0),
        band(kind==-1 ? std::make_unique<Band>(g):nullptr),
        w(g.nc),old(g.nc),adv(g.nc),sgs(g.nc),raw(g.nc),lhs(g.nc),rhs(g.nc) {}
    void eval(const C* input,C* a,C* s,double *coeff) {
        coarse.eval(input,a,s);
        if(kind==-1) {
            band->eval(input,a,s);
            coeff[0]=band->last_mu;
            coeff[1]=band->last_nu;
        } else if(kind==0) {
            for(int j=0;j<g.nc;++j) raw[j]=input[j]/g.g[j];
            coarse.eval(raw.data(),s,nullptr);
            for(int j=0;j<g.nc;++j) s[j]=s[j]*g.g[j]-a[j];
        }
    }
    int evolve(const C* start,C* out,double dt,int steps) {
        if(steps<=0 || steps%5 || dt<=0) return -1;
        std::copy_n(start,g.nc,w.begin());
        std::fill(old.begin(),old.end(),C());
        std::copy_n(start,g.nc,out);
        for(int j=0;j<g.nc;++j) {
            lhs[j]=1+dt*(drag+.5*viscosity*g.q[j]);
            rhs[j]=1-.5*dt*viscosity*g.q[j];
        }
        const auto initial=g.moments(start);
        const double external=-2*g.g[4];
        double coeff[2]={};
        for(int t=1;t<=steps;++t) {
            eval(w.data(),adv.data(),sgs.data(),coeff);
            const double c=(t==1)?1.:1.5, d=(t==1)?0.:.5;
            for(int j=0;j<g.nc;++j) {
                const C nl=(c*adv[j]-d*old[j])+sgs[j];
                const C forcing=(j==4 ? C(external):C());
                w[j]=(rhs[j]*w[j]+dt*(nl+forcing))/lhs[j];
            }
            old.swap(adv);
            for(auto x:w) {
                if(!(std::norm(x)<=1.e8)) return t;
            }
            if(t%(steps/5)==0) {
                const auto current=g.moments(w.data());
                if(current[0]>100*initial[0] || current[1]>100*initial[1]) return t;
                out+=g.nc;
                std::copy(w.begin(),w.end(),out);
            }
        }
        return 0;
    }
};
} // namespace

extern "C" {
void* make_engine(int n,int mode) {
    if(n<32 || n%32 || n>512 || (mode!=-1 && mode!=0 && mode!=2 && mode!=3))
        return nullptr;
    try { return new Engine(n,mode); } catch(...) { return nullptr; }
}
void free_engine(void* p) { delete static_cast<Engine*>(p); }
void eval_engine(void* p,const C* w,C* a,C* s,double* coeff) {
    static_cast<Engine*>(p)->eval(w,a,s,coeff);
}
int run_engine(void* p,const C* w,C* out,double dt,int steps) {
    return static_cast<Engine*>(p)->evolve(w,out,dt,steps);
}
}
