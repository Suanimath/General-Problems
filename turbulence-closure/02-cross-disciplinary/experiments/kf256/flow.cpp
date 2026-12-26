// KF256 -> LES. Same one-frame closures but new force, viscosity and integration.
// Compile THIS file only. All Fourier transforms are normalized on the forward pass.
#include "../multirate/multirate.cpp"

namespace {
struct KF {
    const int mode;
    std::unique_ptr<Rate> kernel;
    Geometry& g;
    Spectrum current,acc,force,raw,buffer,zero;
    Real linear,add;

    KF(int n,int m):mode(m),kernel(new Rate(n,m==1?0:m)),g(kernel->g),
        current(g.nc),acc(g.nc),force(g.nc),raw(g.nc),buffer(g.nc),
        zero(g.nc),linear(5*g.nc),add(5*g.nc) {
        // Input is [y,x] and the archive uses the opposite order.
        // Two ky coefficients because x is the rFFT axis.
        force[4*g.row]=force[(g.n-4)*g.row]=-2*g.g[4*g.row];
    }

    // All modes return the complete filtered advective tendency.
    void tendency(const C* w,C* total) {
        if(mode>1) {
            auto& h=*kernel->ngm;
            h.combine(w,1.,0.);
            h.project(h.tr.work[4],total);
        } else if(mode==1) {
            kernel->base->coarse.eval(w,total,nullptr);
        } else if(mode==0) {
            for(int j=0;j<g.nc;++j) raw[j]=w[j]/g.g[j];
            kernel->base->coarse.eval(raw.data(),total,nullptr);
            for(int j=0;j<g.nc;++j) total[j]*=g.g[j];
        } else {
            auto& b=*kernel->base->band;
            b.visible(w);
            if(mode==-2) kernel->canonicalize(b);
            b.advance_ring();
            if(mode==-2 && kernel->taper<1.)
                for(const auto& k:b.shell) b.mixed[k.idx]*=kernel->taper;
            b.combined_rhs(total);
            if(mode==-2) for(int j=0;j<g.nc;++j) {
                total[j]*=kernel->phase[j];
                b.raw[j]=w[j]/g.g[j];
            }
            b.guard(total,zero.data());
        }
    }

    void reset() {
        if(kernel->ngm) kernel->ngm->reset();
        std::fill(acc.begin(),acc.end(),C());
    }

    // JAX-CFD crank_nicolson_rk4, five explicit stages, linear CN substeps.
    int run(const C* w,C* out,int nsteps,int nframes,double dt) {
        if(nsteps<1 || nframes<1 || nframes>5 || !(dt>0)) return -1;
        constexpr double a[]={0.,.1496590219993,.3704009573644,.6222557631345,.9582821306748,1.};
        constexpr double b[]={0.,-.4178904745,-1.192151694643,-1.697784692471,-1.514183444257};
        constexpr double c[]={.1496590219993,.3792103129999,.8229550293869,.6994504559488,.1530572479681};
        reset();
        std::copy_n(w,g.nc,current.begin());
        std::copy_n(w,g.nc,out);
        for(int s=0;s<5;++s) {
            for(int j=0;j<g.nc;++j) {
                const double t=.5*dt*(a[s+1]-a[s])*(.001*g.q[j]+.1);
                linear[s*g.nc+j]=(1.-t)/(1.+t);
                add[s*g.nc+j]=dt*c[s]/(1.+t);
            }
        }
        const auto first=g.moments(w);
        for(int step=1;step<=nframes*nsteps;++step) {
            for(int s=0;s<5;++s) {
                tendency(current.data(),buffer.data());
                for(int j=0;j<g.nc;++j) {
                    acc[j]=buffer[j]+force[j]+b[s]*acc[j];
                    current[j]=linear[s*g.nc+j]*current[j]+add[s*g.nc+j]*acc[j];
                }
            }
            for(auto z:current) if(!(std::norm(z)<=1.e8)) return step;
            if(step%nsteps==0) {
                auto cur=g.moments(current.data());
                if(cur[0]>100*first[0] || cur[1]>100*first[1]) return step;
                out+=g.nc;
                std::copy(current.begin(),current.end(),out);
            }
        }
        return 0;
    }
};
}

extern "C" {
void* make_kf(int n,int mode) {
    if((n!=32 && n!=64) || mode< -2 ||mode>3) return nullptr;
    try {return new KF(n,mode);} catch(...) {return nullptr;}
}
void free_kf(void* p) {delete static_cast<KF*>(p);}
int run_kf(void* p,const C* w,C* out,int steps,int frames,double dt) {
    return static_cast<KF*>(p)->run(w,out,steps,frames,dt);
}
void eval_kf(void* p,const C* w,C* out) {
    static_cast<KF*>(p)->reset();
    static_cast<KF*>(p)->tendency(w,out);
}
}
