// Same resolved modes, same five-stage integrator and same failure checks.
// All methods take and return filtered vorticity in normalized half spectra.
#include "../kf256/flow.cpp"

namespace {
enum Closure { FAST=-3, EVERY=-4, BALANCE=-5, RING=-6, LEITH=4, JH=5, EXPONENTIAL=6 };

struct Simulation: KF {
    int code;
    const bool visible_state,limited;
    const double nu, ctail;
    Real filter,damp,decay,is_edge;
    double stride=0.,projects=0.,minfactor=1.,saturations=0.,gap=0.,peak=0.;
    std::vector<int> support;

    Simulation(int n,int id,double cells,double visc,int axis,double c):
        KF(n,id>=4 || id==BALANCE?0:(id<=FAST?-1:id)),code(id),
        visible_state(id<1 || id>=4),limited(id<=FAST),nu(visc),ctail(c),
        filter(g.nc),damp(g.nc),decay(g.nc),is_edge(g.nc) {
        const double ratio=cells*cells/4.;
        // With a different Gaussian, change the homogeneous coefficients of
        // the harmonic gradient model. Relative power is the expansion order.
        if((code==2 || code==3) && cells!=2.) {
            auto& ops=kernel->ngm->ops;
            const double a=ratio*g.spacing2;
            for(int j=0;j<g.nc;++j) {
                for(int k:{4,5,10,11}) ops[k].value[j]*=ratio*ratio;
                const double radial=.5*a*g.iq[j]-(code==3?a*a*a*g.q[j]/24.:0.);
                ops[6].value[j]=-(g.x[j]*g.x[j]-g.y[j]*g.y[j])*radial;
                ops[7].value[j]=-2.*g.x[j]*g.y[j]*radial;
                if(code==3) for(int k:{14,15}) ops[k].value[j]*=ratio*ratio*ratio;
            }
        }
        for(int j=0;j<g.nc;++j) {
            filter[j]=std::exp(-.5*ratio*g.spacing2*g.q[j]);
            double r=g.q[j]/(g.h*g.h);
            damp[j]=r*r*r;
            decay[j]=std::exp(-6.*std::pow(r,16));
            int s=std::max(g.x[j],std::abs(g.y[j]));
            if(s<g.h) support.push_back(j);
            is_edge[j]=(s<g.h && s>=7*g.h/8)?1.:0.;
            if(visible_state) {
                g.g[j]=1.;
                kernel->base->g.g[j]=1.;
            }
        }
        std::fill(force.begin(),force.end(),C());
        const double f=-2*(visible_state?1.:filter[4]);
        if(axis==1) force[4*g.row]=force[(g.n-4)*g.row]=f;
        else force[4]=f;
    }

    void refresh(const C* w) {
        auto& b=*kernel->base->band;
        std::fill(b.mixed.begin(),b.mixed.end(),C());
        std::copy_n(w,g.nc,b.raw.begin());
        kernel->canonicalize(b);
        b.advance_ring();
        if(kernel->taper<1.)
            for(const auto& k:b.shell) b.mixed[k.idx]*=kernel->taper;
    }

    void jacobian(const C* w,C* out,int stage) {
        auto& b=*kernel->base->band;
        if(stage==0 || code==EVERY) refresh(w);
        else {
            // Nyquist rows in the small array may hold newly forecast
            // high frequencies in the padded array. Never overwrite them.
            for(int j:support) b.mixed[b.offset[j]]=w[j]*std::conj(kernel->phase[j]);
        }
        auto& tr=b.tr;
        double *x=tr.work[0],*y=tr.work[1],*u=tr.work[2],*v=tr.work[3];
        b.large_gradient(b.px,x);
        b.large_gradient(b.py,y);
        b.large_gradient(b.gx,u);
        b.large_gradient(b.gy,v);
        for(int k=0;k<tr.count;++k) x[k]=x[k]*v[k]-y[k]*u[k];
        tr.forward(x);
        std::fill_n(out,g.nc,C());
        for(int j:support)
            out[j]=kernel->phase[j]*tr.modes[b.offset[j]]*tr.inv_size;
        out[0]=0.;
    }

    void balance(const C* w,C* p) {
        double m=0,u=0,a=0,b=0,e=0,z=0,B=0;
        for(int j=0;j<g.nc;++j) {
            const double d=g.multiplicity[j]*std::norm(w[j]);
            const double r=g.multiplicity[j]*inner(w[j],p[j]);
            m+=d;
            u+=d*g.iq[j];
            a+=d*damp[j]*g.iq[j];
            b+=d*damp[j];
            e+=r*g.iq[j];
            z+=r;
            B+=d*is_edge[j];
        }
        if(!(m>0. && u>0.)) return;
        double S=std::sqrt(m);
        const double dz=std::max(0.,-z)+ctail*S*B;
        const double de=dz/(g.h*(g.h+std::sqrt(S/(pi*nu))));
        const double det=u*b-m*a;
        const double lambda0=det>1.e-12*u*b?(u*(z+dz)-m*(e+de))/det:0.;
        const double lambda=std::clamp(lambda0,0.,2*S);
        const double gamma=std::min({(lambda*a-e-de)/u,(lambda*b-z-dz)/m,2*S});
        if(lambda!=lambda0 || gamma==2*S) ++saturations;
        gap=std::max({gap,(e-lambda*a+gamma*u+de)/(1.+std::abs(e)+de),
                      (z-lambda*b+gamma*m+dz)/(1.+std::abs(z)+dz)});
        for(int j=0;j<g.nc;++j) p[j]+=(gamma-lambda*damp[j])*w[j];
    }

    void global(const C* w,C* out) {
        double m0=0,m1=0,m2=0;
        for(int j=0;j<g.nc;++j) {
            double v=g.multiplicity[j]*std::norm(w[j]);
            m0+=v;
            m1+=v*g.q[j];
            m2+=v*g.q[j]*g.q[j];
        }
        if(!(m0>0.)) return;
        constexpr double cb=.95;
        if(code==LEITH) {
            const double coef=std::sqrt(m1)*std::pow(1./(g.h*std::sqrt(2.)),3);
            for(int j=0;j<g.nc;++j) out[j]-=coef*g.q[j]*w[j];
        } else {
            const double coef=std::sqrt(m2)*std::pow(1./g.h,6)/(1.-cb/std::log(g.h));
            for(int j=0;j<g.nc;++j) out[j]+=coef*g.q[j]*(cb*m1/m0-g.q[j])*w[j];
        }
    }

    void eval(const C* w,C* dst,int stage) {
        if(code==FAST || code==EVERY || code==RING) {
            jacobian(w,dst,stage);
            if(code==RING) {
                auto& b=*kernel->base->band;
                std::copy_n(w,g.nc,b.raw.begin());
                b.guard(dst,zero.data());
            } else balance(w,dst);
        } else if(code==BALANCE || code==0 || code>=4) {
            kernel->base->coarse.eval(w,dst,nullptr);
            if(code==LEITH || code==JH) global(w,dst);
            if(code==BALANCE) balance(w,dst);
        } else tendency(w,dst);
    }

    void start(const C* w) {
        reset();
        for(int j=0;j<g.nc;++j) current[j]=visible_state?w[j]/filter[j]:w[j];
        stride=projects=saturations=gap=peak=0.;
        minfactor=1.;
    }

    int solve(const C* w,C* out,int k,int frames,double dt) {
        if(k<1 || frames<1 || dt<=0.) return -1;
        constexpr double a[]={0.,.1496590219993,.3704009573644,.6222557631345,.9582821306748,1.};
        constexpr double b[]={0.,-.4178904745,-1.192151694643,-1.697784692471,-1.514183444257};
        constexpr double c[]={.1496590219993,.3792103129999,.8229550293869,.6994504559488,.1530572479681};
        start(w);
        std::copy_n(w,g.nc,out);
        for(int s=0;s<5;++s) for(int j=0;j<g.nc;++j) {
            const double t=.5*dt*(a[s+1]-a[s])*(nu*g.q[j]+.1);
            linear[s*g.nc+j]=(1.-t)/(1.+t);
            add[s*g.nc+j]=dt*c[s]/(1.+t);
        }
        const double fade=std::exp(-(.1+nu)*dt);
        const double load=(1.-fade)*std::sqrt(8.)/(.1+nu);
        const auto initial=g.moments(w);
        auto old=g.moments(current.data());
        for(int t=1;t<=frames*k;++t) {
            for(int s=0;s<5;++s) {
                eval(current.data(),buffer.data(),s);
                for(int j=0;j<g.nc;++j) {
                    acc[j]=buffer[j]+force[j]+b[s]*acc[j];
                    current[j]=linear[s*g.nc+j]*current[j]+add[s*g.nc+j]*acc[j];
                }
            }
            stride=t;
            // Count runaway before any envelope action.
            for(int j=0;j<g.nc;++j) {
                double p=std::norm(current[j]);
                if(visible_state) p*=filter[j]*filter[j];
                if(!(p<=1.e8)) return t;
                peak=std::max(peak,p);
            }
            if(code==EXPONENTIAL)
                for(int j=0;j<g.nc;++j) current[j]*=decay[j];
            if(limited) {
                auto cur=g.moments(current.data());
                const double e=fade*std::sqrt(old[0])+.25*load;
                const double z=fade*std::sqrt(old[1])+load;
                double r=1.;
                if(cur[0]>e*e) r=std::min(r,e/std::sqrt(cur[0]));
                if(cur[1]>z*z) r=std::min(r,z/std::sqrt(cur[1]));
                if(r<1.) {
                    ++projects;
                    minfactor=std::min(minfactor,r);
                    for(auto& p:current) p*=r;
                    cur[0]*=r*r;
                    cur[1]*=r*r;
                }
                old=cur;
            }
            if(t%k==0) {
                out+=g.nc;
                for(int j=0;j<g.nc;++j)
                    out[j]=visible_state?current[j]*filter[j]:current[j];
                const auto p=g.moments(out);
                if(p[0]>100*initial[0] || p[1]>100*initial[1]) return t;
            }
        }
        return 0;
    }
};
}

extern "C" {
void* make_climate(int n,int mode,double cells,double visc,int axis,double tail) {
    if(n<32 || n>128 || n%32 || mode< -6 || mode>6 || !(visc>0.) ||
       !(1.<=cells && cells<=4.) || axis<0 || axis>1 || !(tail>=0.)) return nullptr;
    try {return new Simulation(n,mode,cells,visc,axis,tail);} catch(...) {return nullptr;}
}
int climate_run(void* p,const C* w,C* out,int k,int frames,double dt,double* log) {
    auto sim=static_cast<Simulation*>(p);
    const int status=sim->solve(w,out,k,frames,dt);
    log[0]=sim->stride; log[1]=sim->projects; log[2]=sim->minfactor;
    log[3]=sim->saturations; log[4]=sim->gap; log[5]=std::sqrt(sim->peak);
    return status;
}
void climate_eval(void* p,const C* w,C* out) {
    auto sim=static_cast<Simulation*>(p);
    sim->start(w);
    sim->eval(sim->current.data(),out,0);
    if(sim->visible_state)
        for(int k=0;k<sim->g.nc;++k) out[k]*=sim->filter[k];
}
void free_climate(void* p) {delete static_cast<Simulation*>(p);}
}
