// Build as a new shared object. The Cartesian and harmonic implementations
// use identical FFTW plan flags, physical parameters and precision.
#include "../fused/advance.cpp"

namespace {
struct Harmonic {
    Geometry g;
    Transforms tr;
    int order;
    std::vector<Multiplier> ops;
    Spectrum state,nonlinear;
    Real lhs,rhs;

    // D^h f has two real components. Each uses a single real inverse FFT.
    template<class Radial>
    void add(int h,Radial radial,int slot) {
        for(int part=0;part<2;++part) {
            ops.emplace_back(g,h,0,false,tr.work[slot+part]);
            auto& v=ops.back().value;
            for(int j=0;j<g.nc;++j) {
                C p=std::pow(C(g.x[j],g.y[j]),h);
                v[j]=(h%4>=2?-1.:1.)*(part==0?p.real():p.imag())*radial(j);
            }
        }
    }

    Harmonic(int n,int degree):g(n),tr(g.n*3/2,6),order(degree),
            state(g.nc),nonlinear(g.nc),lhs(g.nc),rhs(g.nc) {
        const double a2=g.spacing2,a3=a2*a2/2,a4=order==3?a2*a3/3:0.;
        auto one=[](int) {return 1.;};
        add(1,[&](int j) {return g.iq[j];},0);                         // A1
        add(1,one,2);                                                    // B1
        add(1,[&](int j) {return (.25*a3)*g.q[j];},0);                  // C1
        add(2,[&](int j) {return .5*a2*g.iq[j]-.25*a4*g.q[j];},0);    // A2,C2
        add(2,one,2);
        add(3,[&](int j) {return .25*a3*g.iq[j];},0);
        add(3,one,2);
        if(order==3) {
            add(4,[&](int j) {return .125*a4*g.iq[j];},0);
            add(4,one,2);
        }
    }

    void combine(const C* w,double now,double prev) {
        double *x=tr.work[0],*y=tr.work[1],*u=tr.work[2],*v=tr.work[3];
        double *sum=tr.work[4],*history=tr.work[5];
        for(int j=0;j<4;++j) ops[j].apply(w,tr,g);
        for(int j=0;j<tr.count;++j) {
            const double a=x[j]*v[j]-y[j]*u[j];
            sum[j]=now*a+prev*history[j];
            history[j]=a;
        }
        ops[4].apply(w,tr,g);
        ops[5].apply(w,tr,g);
        for(int j=0;j<tr.count;++j) sum[j]+=u[j]*y[j]-v[j]*x[j];
        for(size_t k=6;k<ops.size();k+=4) {
            for(int j=0;j<4;++j) ops[k+j].apply(w,tr,g);
            for(int j=0;j<tr.count;++j) sum[j]+=x[j]*v[j]-y[j]*u[j];
        }
    }

    void project(double *src,C *out) {
        tr.forward(src);
        std::fill_n(out,g.nc,C());
        for(int y=1-g.h;y<g.h;++y) {
            const C* a=tr.modes+tr.idx(y,0);
            C* b=out+(y<0?y+g.n:y)*g.row;
            for(int x=0;x<g.h;++x) b[x]=a[x]*tr.inv_size;
        }
        out[0]=0;
    }

    void split(const C* w,C* a,C* s) {
        std::fill_n(tr.work[5],tr.count,0.);
        combine(w,0,0);
        project(tr.work[5],a);
        project(tr.work[4],s);
    }

    int run(const C* w,C* out,double dt,int steps) {
        if(steps<=0 || steps%5 || dt<=0) return -1;
        std::copy_n(w,g.nc,state.begin());
        std::copy_n(w,g.nc,out);
        std::fill_n(tr.work[5],tr.count,0.);
        for(int j=0;j<g.nc;++j) {
            lhs[j]=1+dt*(drag+.5*viscosity*g.q[j]);
            rhs[j]=1-.5*dt*viscosity*g.q[j];
        }
        const auto before=g.moments(w);
        const double external=-2*g.g[4];
        for(int t=1;t<=steps;++t) {
            combine(state.data(),t==1?1.:1.5,t==1?0.:-.5);
            project(tr.work[4],nonlinear.data());
            for(int j=0;j<g.nc;++j) {
                const C forcing=(j==4 ? C(external):C());
                state[j]=(rhs[j]*state[j]+dt*(nonlinear[j]+forcing))/lhs[j];
            }
            for(auto z:state) if(!(std::norm(z)<=1.e8)) return t;
            if(t%(steps/5)==0) {
                const auto current=g.moments(state.data());
                if(current[0]>100*before[0] || current[1]>100*before[1]) return t;
                out+=g.nc;
                std::copy(state.begin(),state.end(),out);
            }
        }
        return 0;
    }
};
}

extern "C" {
void* make_harmonic(int n,int order) {
    if(n<32 || n%32 || n>512 || (order!=2 && order!=3)) return nullptr;
    try { return new Harmonic(n,order); } catch(...) { return nullptr; }
}
void free_harmonic(void *p) { delete static_cast<Harmonic*>(p); }
void eval_harmonic(void *p,const C* w,C* a,C* s) {
    static_cast<Harmonic*>(p)->split(w,a,s);
}
int run_harmonic(void *p,const C* w,C* out,double dt,int steps) {
    return static_cast<Harmonic*>(p)->run(w,out,dt,steps);
}
}
