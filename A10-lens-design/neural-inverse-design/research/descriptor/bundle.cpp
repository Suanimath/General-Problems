// DG26. Fuse existing spherical ray optics with residual assembly.
// Same input rays and cost. Reference evaluator remains independent of this wrapper.
#ifndef DG_OPTICS
#define DG_OPTICS
#endif
#include "../joint_design/rays.cpp"
#include <vector>
namespace {
using std::sqrt;
constexpr int groups[11]={0,0,1,1,1,2,3,3,3,4,4};
constexpr int glasses[6]={0,2,3,6,7,9};
constexpr int curved[10]={0,1,2,3,4,6,7,8,9,10};
template<int K> struct Jet {
    double a[K]{};
    double& operator[](int i){return a[i];}
    double val()const{return a[0];}
    Jet operator-(const Jet& b)const{
        Jet r; for(int j=0;j<K;++j)r[j]=a[j]-b.a[j];return r;
    }
    Jet operator+(const Jet& b)const{
        Jet r; for(int j=0;j<K;++j)r[j]=a[j]+b.a[j];return r;
    }
    Jet operator*(double b)const{
        Jet r;for(int j=0;j<K;++j)r[j]=a[j]*b;return r;
    }
    void put(double* b)const{std::copy(a,a+K,b);}
};
template<int K> Jet<K> from(const double* a,int l,const double* info){
    Jet<K> r;
    if constexpr(K==1)r[0]=*a;
    else{
        std::copy(a,a+20,r.a);
        for(int j=0;j<6;++j){
            r[20+6*l+j]=a[20+j];
            if(l)r[20+j]=a[27]*info[46+j];
        }
    }
    return r;
}
template<int K> int limits(const double* x,const double* p,const Jet<K>* cover,
                           const Jet<K>* chief,double* result){
    using J=Jet<K>;
    const double margin=p[0],buff=p[1],sign=p[2],center=p[3],edge=p[4],dist=p[5];
    const int pivot=int(p[6]);
    constexpr double cap=.957;
    J q[11],rim[11],d[11];double c[11];int ids[5]={0,2,5,6,9};
    auto seed=[&](double v,int i){
        J out;out[0]=v;
        if constexpr(K>1){if(i>=0)out[1+i]=1.;}
        return out;
    };
    auto slope=[&](int i,int k){
        J r=q[k]*c[i];
        if constexpr(K>1){if(ic[i]>=0)r[ic[i]+1]+=.01*q[k].val();}
        return r;
    };
    auto sag=[&](int i,int k,bool hinge){
        const double u=c[i]*q[k].val(),t=hinge?std::clamp(u,-cap,cap):u;
        const double v=sqrt(1.-t*t),B=1./(v*(1.+v));
        const double A=t/(1.+v)+B*(u-t);
        const double h=q[k].val();
        J r;
        if(hinge){
            r=q[k]*A+slope(i,k)*(h*B);
            r[0]=h*A;
        }else{
            const double a=c[i]*h*h/(1.+v);
            r=q[k]*(u/v);
            if constexpr(K>1){if(ic[i]>=0)r[ic[i]+1]+=.005*(h*h+a*a)/v;}
            r[0]=a;
        }
        return r;
    };
    for(int i=0;i<11;++i){
        q[i]=cover[i]*(1.+buff);
        c[i]=ic[i]>=0?.01*x[ic[i]]:0.;
        if(!(std::abs(c[i]*q[i].val())<1.))return 200+i;
        d[i]=seed(it[i]<0?fixed(i):x[it[i]],it[i]);
        rim[i]=sag(i,i,false);
        int &idx=ids[groups[i]];
        if(q[idx].val()<q[i].val())idx=i;
    }
    J rows[48];int count=0;
    for(int i=0;i<10;++i){
        int k=q[i].val()<q[i+1].val()?i:i+1;
        J a=sag(i+1,k,false)-sag(i,k,false),b=rim[i+1]-rim[i],w;
        if(a.val()<0.)w=a;
        if(b.val()<w.val())w=b;
        rows[count]=d[i]+w;rows[count++][0]-=margin;
    }
    rows[count++]=seed(x[18]-3.1,18);
    rows[count]=seed(x[pivot],pivot)*sign;rows[count++][0]-=.10001;
    if(p[7]){
        for(int i=0;i<10;++i){
            int l=ids[groups[i]],r=ids[groups[i+1]];
            int k=i==4?l:i==5?r:q[l].val()<q[r].val()?l:r;
            J g=sag(i+1,k,true)-sag(i,k,true);
            rows[count]=g.val()<0.?d[i]+g:d[i];
            rows[count++][0]-=margin;
        }
        for(int s:curved){
            J u=slope(s,ids[groups[s]]);
            rows[count]=u*(u.val()>0.?-10.:u.val()<0.?10.:0.);
            rows[count++][0]=(cap-std::abs(u.val()))*10.;
        }
    }
    if(center)for(int s:glasses){rows[count]=d[s];rows[count++][0]-=center;}
    if(edge)for(int s:glasses){rows[s][0]-=edge-margin;if(p[7])rows[s+12][0]-=edge-margin;}
    if(dist)for(int sg:{-1,1})for(int j=0;j<2;++j){
        const double target=p[10+j];
        rows[count]=chief[(j+1)*2+1]*sg;
        rows[count++][0]=target*dist+sg*(chief[(j+1)*2+1].val()-target);
    }
    if(count!=int(p[12]))return 212;
    for(int i=0;i<count;++i)rows[i].put(result+K*i);
    return 0;
}

template<int K> int bundle(const double* z,const double* p,const double* rays,int count,
                   const double* weights,const double* scaled,const int* fields,
                   const int* pick,int main,int rows,double* residual,double* h,double* small,
                   const double* extra=nullptr){
    using J=Jet<K>;
    constexpr bool grad=K>1;
    const double beta=p[8],lat=p[9];
    // Storage compiled separately for widths 1 and 38, with 26/28 trace entries.
    double info[106+11*28]{};
    std::vector<double> tmp(size_t(count)*2*(grad?28:1));
    std::vector<J> y(size_t(count)*6);
    J cover[11];
    auto at=[&](int l,int i,int j)->J& {return y[(l*count+i)*2+j];};
    for(int l=0;l<3;++l){
        const double* w=l?z+19+6*l:nullptr;
        int err=grad?(l?scan<true,true>(z,33.33,rays,count,tmp.data(),info,w):
                    scan<true>(z,33.33,rays,count,tmp.data(),info,w)):
                    scan<false>(z,33.33,rays,count,tmp.data(),info,w);
        if(err)return err;
        const int stride=grad?(l?28:26):1;
        for(int j=0;j<11;++j){
            auto a=info+106+j*(l&&grad?28:26);
            if(*a>cover[j].val())cover[j]=from<K>(a,l,info);
        }
        for(int i=0;i<count*2;++i)y[2*l*count+i]=from<K>(tmp.data()+i*stride,l,info);
    }
    if(extra){
        for(int j=0;j<11;++j)if(extra[K*j]>cover[j].val())
            std::copy(extra+K*j,extra+K*(j+1),cover[j].a);
    }
    int err=limits(z,p,cover,y.data(),h);
    if(err)return err;
    if(pick){
        constexpr int chief[7]={0,1,1,1,2,2,2};
        int t=0;
        for(int l=0;l<3;++l)for(int i=0;i<7;++i)for(int j=0;j<2;++j)
            ((at(l,pick[i+3],j)-at(l,chief[i],j))*(i?1./sqrt(27.):sqrt(2.)/sqrt(27.))).put(small+K*t++);
        if(beta>0.)for(int l=0;l<3;++l)for(int i=1;i<=2;++i){
            J center=(at(0,i,1)+at(1,i,1)+at(2,i,1))*(1./3.);
            ((at(l,i,1)-center)*sqrt(beta/9.)).put(small+K*t++);
        }
    }
    if(main==0)return 0;
    J mu[3][3],center[3];
    int r=0;
    for(int l=0;l<3;++l)for(int i=3;i<main;++i) {
        const int f=fields[i-3];
        for(int j=0;j<2;++j)((at(l,i,j)-at(l,f,j))*scaled[i-3]).put(residual+K*r++);
        mu[l][f]=mu[l][f]+at(l,i,1)*weights[i-3];
    }
    for(int f=0;f<3;++f)center[f]=(mu[0][f]+mu[1][f]+mu[2][f])*(1./3.);
    if(beta>0.)for(int l=0;l<3;++l)for(int i=3;i<main;++i){
        (at(l,i,0)*(scaled[i-3]*sqrt(beta))).put(residual+K*r++);
        ((at(l,i,1)-center[fields[i-3]])*(scaled[i-3]*sqrt(beta))).put(residual+K*r++);
    }
    if(lat>0.)for(int i=1;i<=2;++i)for(int l=0;l<3;++l)
        ((mu[l][i]-center[i])*sqrt(lat/9.)).put(residual+K*r++);
    return r==rows?0:222;
}
}
extern "C" int dg_bundle(int grad,const double* z,const double* p,const double* rays,int count,
                      const double* weights,const double* scaled,const int* fields,
                      const int* pick,int main,int rows,double* residual,double* h,double* small){
    if(count<3 || main>count || (main && main<3))return 223;
    const int expected=main?6*(main-3)*(1+(p[8]>0.))+6*(p[9]>0.):0;
    if(expected!=rows||((main==0 && count!=10)||(!main&&!pick)))return 224;
    if(grad)return bundle<38>(z,p,rays,count,weights,scaled,fields,pick,main,rows,residual,h,small);
    return bundle<1>(z,p,rays,count,weights,scaled,fields,pick,main,rows,residual,h,small);
}

extern "C" int dg_bundle_extra(int grad,const double* z,const double* p,const double* rays,int count,
                      const double* weights,const double* scaled,const int* fields,
                      const int* pick,int main,int rows,double* residual,double* h,double* small,const double* extra){
    if(count<3 || main>count || (main && main<3))return 223;
    const int expected=main?6*(main-3)*(1+(p[8]>0.))+6*(p[9]>0.):0;
    if(expected!=rows||((main==0 && count!=10)||(!main&&!pick)))return 224;
    if(grad)return bundle<38>(z,p,rays,count,weights,scaled,fields,pick,main,rows,residual,h,small,extra);
    return bundle<1>(z,p,rays,count,weights,scaled,fields,pick,main,rows,residual,h,small,extra);
}


#include "aimed_rim.hpp"
