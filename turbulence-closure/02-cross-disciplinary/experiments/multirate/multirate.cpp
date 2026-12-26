// Explicit multirate extension. Form resolved advection at every step.
// Compile this translation unit only. See PLAN.md for pre-specified schedules.
#include "../harmonic/harmonic.cpp"

namespace {
struct Refresh {
    const bool active;
    double theta;
    Refresh(int j,int rule,int& recent,int& earlier) :
        active(rule==1 || j<3 || j%4==0),theta(0) {
        if(active) { earlier=recent; recent=j; }
        else if(rule==4) theta=double(j-recent)/(recent-earlier);
    }
};

// A real snapshot of the SGS term on the large physical mesh is sufficient.
// Linear prediction commutes with projection so we never need a separate FFT.
struct RateNGM: Harmonic {
    Real last,prior,previous;
    RateNGM(int n,int k):Harmonic(n,k),last(tr.count),prior(tr.count),previous(tr.count){}
    void step(const C* w,C *dst,const Refresh& mode,int j) {
        const double c=j?1.5:1.,d=j?-.5:0.;
        double *sum=tr.work[4],*adv=tr.work[5];
        if(mode.active) {
            combine(w,0,0);
            prior.swap(last);
            for(int i=0;i<tr.count;++i) last[i]=sum[i];
        } else {
            for(int i=0;i<4;++i) ops[i].apply(w,tr,g);
            for(int i=0;i<tr.count;++i)
                adv[i]=tr.work[0][i]*tr.work[3][i]-tr.work[1][i]*tr.work[2][i];
        }
        if(mode.active) {
            for(int i=0;i<tr.count;++i) {
                sum[i]=c*adv[i]+d*previous[i]+last[i];
                previous[i]=adv[i];
            }
        } else {
            for(int i=0;i<tr.count;++i) {
                sum[i]=c*adv[i]+d*previous[i]+last[i]+mode.theta*(last[i]-prior[i]);
                previous[i]=adv[i];
            }
        }
        project(sum,dst);
    }
    void reset() {
        std::fill(previous.begin(),previous.end(),0.);
        std::fill_n(tr.work[5],tr.count,0.);
    }
};

struct Rate {
    const int kind;
    Geometry g;
    std::unique_ptr<RateNGM> ngm;
    std::unique_ptr<Engine> base;
    Spectrum state,nonlinear,latest,prior,old,adv,proposed,phase,sx,sy;
    Real lhs,rhs;
    int updates=0,corrections=0;
    double taper=1.;

    Rate(int n, int mode):
        kind(mode),g(n),
        ngm(mode>0?new RateNGM(n,mode):nullptr),
        base(mode<=0?new Engine(n,mode<0?-1:0):nullptr),
        state(g.nc),nonlinear(g.nc),latest(g.nc),prior(g.nc),old(g.nc),adv(g.nc),
        proposed(g.nc),phase(g.nc),sx(g.row),sy(g.n),lhs(g.nc),rhs(g.nc){}

    void canonicalize(Band& band) {
        // First Fourier coefficients of W^2, including conjugate half-plane.
        C x(0),y(0);
        double total=0;
        for(int r=0;r<g.n;++r) {
            const C* w=band.raw.data()+r*g.row;
            const C* before=band.raw.data()+((r+g.n-1)%g.n)*g.row;
            total+=std::norm(w[0]);
            y+=w[0]*std::conj(before[0]);
            for(int k=1;k<g.h;++k) {
                total+=2*std::norm(w[k]);
                x+=2.*w[k]*std::conj(w[k-1]);
                y+=2.*w[k]*std::conj(before[k]);
            }
        }
        auto soft=[&](C c) {
            if(!total) return 0.;
            double u=std::min(1.,4096*std::abs(c)/total);
            return u*(2-u);
        };
        taper=soft(x)*soft(y);
        const double alpha=std::arg(x),beta=std::arg(y);
        for(int k=0;k<g.row;++k) sx[k]=std::polar(1.,k*alpha);
        for(int k=0;k<g.n;++k) sy[k]=std::polar(1.,(k>g.h?k-g.n:k)*beta);
        for(int j=0;j<g.nc;++j) {
            phase[j]=sx[g.x[j]]*sy[j/g.row];
            band.raw[j]*=std::conj(phase[j]);
            band.mixed[band.offset[j]]=band.raw[j];
        }
    }

    void anchored(const C* w,C* a,C* s) {
        Band& b=*base->band;
        base->coarse.eval(w,a,nullptr);
        b.visible(w);
        canonicalize(b);
        b.advance_ring();
        if(taper<1.) for(const auto& k:b.shell) b.mixed[k.idx]*=taper;
        b.combined_rhs(s);
        for(int j=0;j<g.nc;++j) {
            s[j]*=phase[j];
            b.raw[j]=w[j]/g.g[j];
        }
        b.guard(s,a);
    }

    void nonlinear_step(const C* w,C* dst,const Refresh& mode,int t) {
        if(mode.active) ++updates;
        if(ngm) { ngm->step(w,dst,mode,t); return; }
        const C *use;
        if(mode.active) {
            prior.swap(latest);
            double coeff[2]={};
            if(kind==-2) anchored(w,adv.data(),latest.data());
            else base->eval(w,adv.data(),latest.data(),coeff);
            use=latest.data();
        } else {
            base->coarse.eval(w,adv.data(),nullptr);
            if(kind<0) {
                Band& b=*base->band;
                for(int k=0;k<g.nc;++k) {
                    b.raw[k]=w[k]/g.g[k];
                    proposed[k]=(adv[k]+latest[k]+mode.theta*(latest[k]-prior[k]))/g.g[k];
                }
                b.guard(proposed.data(),adv.data());
                if(b.last_nu>0) ++corrections;
            } else {
                for(int k=0;k<g.nc;++k)
                    proposed[k]=latest[k]+mode.theta*(latest[k]-prior[k]);
            }
            use=proposed.data();
        }
        double c=t?1.5:1.,d=t?-.5:0.;
        for(int k=0;k<g.nc;++k) dst[k]=c*adv[k]+d*old[k]+use[k];
        old.swap(adv);
    }

    int run(const C* w,C* out,double dt,int steps,int rule) {
        if(steps<=0 || steps%5 || dt<=0 || (rule!=1 && rule!=4 && rule!=-4)) return -1;
        updates=corrections=0;
        if(rule==1 && kind!=-2) {
            updates=steps;
            if(ngm) return ngm->run(w,out,dt,steps);
            return base->evolve(w,out,dt,steps);
        }
        if(ngm) ngm->reset();
        std::copy_n(w,g.nc,state.begin());
        std::copy_n(w,g.nc,out);
        std::fill(old.begin(),old.end(),C());
        for(int j=0;j<g.nc;++j) {
            lhs[j]=1+dt*(drag+.5*viscosity*g.q[j]);
            rhs[j]=1-.5*dt*viscosity*g.q[j];
        }
        const auto before=g.moments(w);
        const double external=-2*g.g[4];
        int a=0,b=0;
        for(int t=0;t<steps;++t) {
            const Refresh r(t,rule,a,b);
            nonlinear_step(state.data(),nonlinear.data(),r,t);
            for(int j=0;j<g.nc;++j) {
                const C forcing=(j==4 ? C(external):C());
                state[j]=(rhs[j]*state[j]+dt*(nonlinear[j]+forcing))/lhs[j];
            }
            for(auto z:state) if(!(std::norm(z)<=1.e8)) return t+1;
            if((t+1)%(steps/5)==0) {
                const auto current=g.moments(state.data());
                if(current[0]>100*before[0] || current[1]>100*before[1]) return t+1;
                out+=g.nc;
                std::copy(state.begin(),state.end(),out);
            }
        }
        return 0;
    }
};
}

extern "C" {
void* make_rate(int n,int mode) {
    if(n<32 || n%32 || n>512 || (mode!=3 && mode!=2 && mode!=0 && mode!=-1 && mode!=-2))
        return nullptr;
    try {return new Rate(n,mode);} catch(...) {return nullptr;}
}
void free_rate(void* p) { delete static_cast<Rate*>(p); }
int run_rate(void* p,const C* w,C* out,double dt,int steps,int rule,int* counters) {
    auto engine=static_cast<Rate*>(p);
    int status=engine->run(w,out,dt,steps,rule);
    counters[0]=engine->updates;
    counters[1]=engine->corrections;
    return status;
}
double eval_aligned(void* p,const C* w,C* a,C* s) {
    auto engine=static_cast<Rate*>(p);
    if(engine->kind!=-2) return -1.;
    engine->anchored(w,a,s);
    return engine->taper;
}
}
