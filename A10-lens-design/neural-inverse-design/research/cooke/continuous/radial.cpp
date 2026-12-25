// C18. Exhaustive branch and bound over the physical collimated input cone.
// rho∈[0,18], u=cos(phi)∈[-1,1], t=tan(field)/tan(20 degrees)∈[0,1].
// x components scaled by sqrt(1-u^2). Each partial derivative is w.r.t. rho.
#include "exact.hpp"
#include <array>
#include <vector>
#include <cstdio>
#include <exception>
namespace {
using I=Box<40>;
constexpr i64 S=I::S;
struct Jet{
    I v,d;
    Jet(I v=0,I d=0):v(v),d(d){}
    Jet(int a):v(a),d(0){}
    friend Jet operator+(Jet a,Jet b){return {a.v+b.v,a.d+b.d};}
    friend Jet operator-(Jet a,Jet b){return {a.v-b.v,a.d-b.d};}
    friend Jet operator*(Jet a,Jet b){return {a.v*b.v,a.d*b.v+a.v*b.d};}
    friend Jet operator/(Jet a,Jet b){
        I q=a.v/b.v;
        return {q,(a.d-q*b.d)/b.v};
    }
    friend Jet root(Jet a){I q=root(a.v);return {q,a.d/(2*q)};}
    friend Jet sq(Jet a){return {sq(a.v),2*a.v*a.d};}
};
struct Model{
    I c[6],d[6],n[7],stop,beta;
    I semi[3]={I::rational(1045,100),I::rational(58,10),I::rational(725,100)};
    Model(const i64*p){
        for(int i=0;i<6;i++){c[i]=I::load(p+2*i);d[i]=I::load(p+12+2*i);}
        for(int i=0;i<7;i++)n[i]=I::load(p+24+2*i);
        stop=I::load(p+38);beta=I::load(p+40);
    }
};
struct Region {I r,u,t;int band,depth;};
enum {INNER=0,BELT=1,OUTER=2};
struct Checker{
    Model m;
    std::vector<Region> pending;
    i64 stats[16]={}; // accepted boxes, processed, depth, derivative, clearances etc.
    int reason=0;
    Checker(const i64*p,int band):m(p){
        I cuts[4]={0,I::rational(21,4),I::rational(6,1),18};
        pending.push_back({{cuts[band].l,cuts[band+1].h},{-S,S},{0,S},band,0});
        for(int k=5;k<13;k++)stats[k]=1000*S;
    }
    bool verify(Region b){
        bool outer=b.band==OUTER;
        I Q=1-sq(b.u),w=1/root(1+sq(m.beta*b.t));
        Jet X(b.r,1),Y=b.u*X-(I::rational(11,2)*b.t);
        Jet U=0,V=m.beta*b.t*w,W=w;
        bool blocked=false;
        i64 cap[3]={1000*S,1000*S,1000*S},slope=1000*S,slack=1000*S,branch=1000*S;
        for(int i=0;i<6;i++){
            Jet R2=Q*sq(X)+sq(Y);
            Jet B=W-m.c[i]*(Q*X*U+Y*V);
            I n2=sq(m.n[i]),delta=sq(m.n[i+1])-n2;
            Jet disc=sq(B)-(sq(m.c[i])*n2)*R2;
            if(B.v.l<=0||disc.v.l<=0||(disc.v+delta).l<=0){reason=10+i;return false;}
            Jet q=root(disc);
            Jet step=m.c[i]*R2/(B+q);
            Jet h=X+step*U,y=Y+step*V,z=step*W;
            I local=sq(m.semi[i/2])-(Q*sq(h.v)+sq(y.v));
            if(outer&&local.h<0){stats[13]++;return true;}
            if(local.l<=0)blocked=true;
            cap[i/2]=std::min(cap[i/2],local.l);
            branch=std::min({branch,B.v.l,disc.v.l,(disc.v+delta).l,(1-m.c[i]*z.v).l});
            if((1-m.c[i]*z.v).l<=0){reason=20+i;return false;}
            Jet mu=delta/(q+root(disc+delta));
            U=U-mu*m.c[i]*h;V=V-mu*m.c[i]*y;W=W+mu*(1-m.c[i]*z);
            if(W.v.l<=0){reason=30+i;return false;}
            branch=std::min(branch,W.v.l);
            if(i==3){
                Jet L=(2-z)/W,px=h+L*U,py=y+L*V;
                Jet test=Q*sq(px)+sq(py)-sq(m.stop);
                if(outer){
                    if(test.v.l>0){stats[14]++;return true;}
                    reason=40;return false;
                }
                if(b.band==INNER){
                    if(test.v.h>=0){reason=41;return false;}
                    slack=-test.v.h;
                }else{
                    if(test.d.l<=2*S){reason=42;return false;}
                    slope=test.d.l;
                }
                // Boundary verification requires the unmasked stop map for
                // all belt rays, even if the corresponding glass is too small.
                if(test.v.l>0){stats[15]++;break;}
                if(blocked){reason=43;return false;}
            }
            if(i==5&&blocked){reason=44;return false;}
            Jet L=(m.d[i]-z)/W;
            X=h+L*U;Y=y+L*V;
        }
        stats[5]=std::min(stats[5],slope);stats[6]=std::min(stats[6],slack);
        stats[7]=std::min(stats[7],branch);
        if(!blocked)for(int j=0;j<3;j++)stats[j+8]=std::min(stats[j+8],cap[j]);
        return true;
    }
    bool split(Region b){
        I z[3]={b.r,b.u,b.t};
        i64 width[3]={z[0].h-z[0].l,6*(z[1].h-z[1].l),6*(z[2].h-z[2].l)};
        int id=std::max_element(width,width+3)-width;
        i64 mid=(z[id].l+z[id].h)>>1;
        if(mid<=z[id].l||mid>=z[id].h||b.depth>=72)return false;
        I orig=z[id];
        z[id].l=mid;
        pending.push_back({z[0],z[1],z[2],b.band,b.depth+1});
        z[id]={orig.l,mid};
        pending.push_back({z[0],z[1],z[2],b.band,b.depth+1});
        return true;
    }
    int advance(int count){
        for(int i=0;i<count&&!pending.empty();i++){
            Region b=pending.back();pending.pop_back();stats[3]++;
            stats[4]=std::max<i64>(stats[4],b.depth);
            bool passed=false;
            try{passed=verify(b);}
            catch(const std::overflow_error&){reason=50;}
            catch(const std::domain_error&){reason=51;}
            if(passed){stats[b.band]++;continue;}
            if(!split(b)){
                std::fprintf(stderr,"unresolved %d rho %.12g..%.12g u %.12g..%.12g t %.12g..%.12g\n",
                   reason,b.r.small(),b.r.big(),b.u.small(),b.u.big(),b.t.small(),b.t.big());
                return -reason;
            }
        }
        return pending.empty()?1:0;
    }
};
}
extern "C" void* radial_start(const i64*p,int band){
    if(band<0||band>2)return nullptr;
    try{return new Checker(p,band);}catch(...){return nullptr;}
}
extern "C" int radial_step(void*ptr,int count,i64*stats){
    try{
        auto*c=static_cast<Checker*>(ptr);
        int state=c->advance(count);
        std::copy(c->stats,c->stats+16,stats);
        return state;
    }catch(...){return -90;}
}
extern "C" void radial_end(void*ptr){delete static_cast<Checker*>(ptr);}
