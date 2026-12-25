// C18 integer Chebyshev evaluation, residual bounds and moment integration.
// The only role of interpolation is to propose a polynomial. All quantities
// checked here are exact integers or outward intervals, including the grid.
#include "exact.hpp"
#include <cstdio>
#include <vector>
#include <exception>
namespace {
// dot along an axis with n coefficients, m output points, for each of outside
// blocks with inner stride stride. The matrix entries are dyadics scaled by 2^62.
void apply(const i64*x,i64*z,int outside,int n,int stride,int m,const i64*M){
    for(int p=0;p<outside;p++){
        for(int j=0;j<m;j++){
            if(stride==1){
                i128 r=0;
                for(int k=0;k<n;k++)r+=i128(x[p*n+k])*M[j*n+k];
                z[p*m+j]=checked((r+(i128(1)<<61))>>62);
            }else{
                for(int a=0;a<stride;a++){
                    i128 r=0;
                    for(int k=0;k<n;k++)r+=i128(x[(p*n+k)*stride+a])*M[j*n+k];
                    z[(p*m+j)*stride+a]=checked((r+(i128(1)<<61))>>62);
                }
            }
        }
    }
}
void poly(const i64*c,i64*out,int A,int B,int C,int a,int b,int d,
          const i64*R,const i64*U,const i64*T){
    // ||c||_1 <= 2^62 in input integers. After each pass, at most
    // A*B+A+1 half-ulp errors can contribute to an output. Consequently
    // every 128-bit accumulator has magnitude < (2^62+10^5)*2^62.
    i128 sum=0;
    for(int j=0;j<A*B*C;j++)sum+=c[j]>=0?i128(c[j]):-i128(c[j]);
    if(sum>(i128(1)<<62)||A>128||B>128||C>128)throw std::overflow_error("coefficient mass");
    for(auto pair:{std::pair{R,a*A},std::pair{U,b*B},std::pair{T,d*C}}){
        for(int j=0;j<pair.second;j++)
            if(pair.first[j]<-(i64(1)<<62)||pair.first[j]>(i64(1)<<62))throw std::overflow_error("basis");
    }
    std::vector<i64> y(A*B*d),z(A*b*d);
    apply(c,y.data(),A*B,C,1,d,T);
    apply(y.data(),z.data(),A,B,d,b,U);
    apply(z.data(),out,1,A,b*d,a,R);
}
using I=Box<55>;
constexpr int N=48;
struct Setup {
    I c[6],gap[6],n[7],stop,beta;
    Setup(const i64*p){
        for(int i=0;i<6;i++){ c[i]=I::load(p+2*i);gap[i]=I::load(p+12+2*i);}
        for(int i=0;i<7;i++)n[i]=I::load(p+24+2*i);
        stop=I::load(p+38);beta=I::load(p+40);
    }
};
I enclose(i64 raw,int shift,i64 e){
    return {checked((i128(raw)-e)>>shift),checked(-((-i128(raw)-e)>>shift))};
}
void bound(i64*x,I z){ x[0]=std::min(x[0],z.l);x[1]=std::max(x[1],z.h); }
void add(i64*x,I z){ z=z+I::load(x);x[0]=z.l;x[1]=z.h; }
// slots 0..47 surrogate ranges. 48 M^2. 49..90 seven equations per face.
// 91..93 boundary equations, 94..95 image. 96..119 R^2, T^2, cosines (times n).
void sweep(int a,int b,int d,int lo,int hi,const i64*values,const i64*scales,i64 e,
         const i64*R,const i64*U,const i64*T,const i64*wr,const i64*wu,
         const i64*params,i64*ranges,i64*moments){
    Setup p(params);
    I z[N];
    for(int i=0;i<N;i++)if(scales[i]<55||scales[i]>100)throw std::domain_error("scales");
    I half=I::rational(1,2);
    int count=a*b*d;
    for(int i=lo;i<hi;i++){
        I r=(1+enclose(R[i],7,1))*half;
        for(int j=0;j<b;j++){
            I u=enclose(U[j],7,1),Q=1-sq(u);
            I wt=I::load(wr+2*i)*I::load(wu+2*j);
            for(int k=0;k<d;k++){
                I t=(1+enclose(T[k],7,1))*half;
                int pos=(i*b+j)*d+k;
                for(int f=0;f<N;f++){
                    z[f]=enclose(values[f*count+pos],scales[f]-55,e);
                    bound(ranges+2*f,z[f]);
                }
                auto keep=[&](int m,I v){bound(ranges+2*m,v);};
                I C=z[0],bt=p.beta*t;
                I U0=0,V0=bt*z[1],W0=z[1];
                keep(48,sq(W0)*(1+sq(bt))-1);
                I x0=0,y0=0,z0=0;
                for(int g=0;g<6;g++){
                    I*s=z+2+7*g;
                    I x=s[0],y=s[1],Z=s[2],a1=s[3],a2=s[4],a3=s[5],mu=s[6];
                    I c=p.c[g],cz=1-c*Z;
                    int m=49+7*g;
                    if(g==0){
                        keep(m,x-r*C);
                        keep(m+1,y+I::rational(11,2)*t-u*r*C-bt*Z);
                    }else{
                        I step=p.gap[g-1]+Z-z0;
                        keep(m,(x-x0)*W0-step*U0);
                        keep(m+1,(y-y0)*W0-step*V0);
                    }
                    I R2=Q*sq(x)+sq(y),T2=Q*sq(a1)+sq(a2);
                    keep(m+2,Z-c*half*(R2+sq(Z)));
                    keep(m+3,a1-U0+mu*c*x);
                    keep(m+4,a2-V0+mu*c*y);
                    keep(m+5,a3-W0-mu*cz);
                    keep(m+6,T2+sq(a3)-sq(p.n[g+1]));
                    keep(96+4*g,R2);
                    keep(97+4*g,T2);
                    keep(98+4*g,W0*cz-c*(Q*U0*x+V0*y));
                    keep(99+4*g,a3*cz-c*(Q*a1*x+a2*y));
                    if(i==0&&g==3){
                        keep(91,(z[46]-x)*a3-(2-Z)*a1);
                        keep(92,(z[47]-y)*a3-(2-Z)*a2);
                        keep(93,Q*sq(z[46])+sq(z[47])-sq(p.stop));
                    }
                    U0=a1;V0=a2;W0=a3;
                    x0=x;y0=y;z0=Z;
                }
                keep(94,(z[44]-x0)*W0-(p.gap[5]-z0)*U0);
                keep(95,(z[45]+50*bt-y0)*W0-(p.gap[5]-z0)*V0);
                I w=wt*sq(C);
                add(moments+6*k,w);
                add(moments+6*k+2,w*z[45]);
                add(moments+6*k+4,w*(Q*sq(z[44])+sq(z[45])));
            }
        }
    }
}
}
extern "C" int verify_poly(const i64*c,i64*out,int A,int B,int C,int a,int b,int d,
           const i64*R,const i64*U,const i64*T){
    try{poly(c,out,A,B,C,a,b,d,R,U,T);return 0;}
    catch(const std::exception&ex){std::fprintf(stderr,"%s\n",ex.what());return 1;}
}
extern "C" int verify_grid(int a,int b,int d,int lo,int hi,const i64*values,const i64*scales,i64 e,
         const i64*R,const i64*U,const i64*T,const i64*wr,const i64*wu,
         const i64*params,i64*ranges,i64*moments){
    try{sweep(a,b,d,lo,hi,values,scales,e,R,U,T,wr,wu,params,ranges,moments);return 0;}
    catch(const std::exception&ex){std::fprintf(stderr,"%s\n",ex.what());return 1;}
}
