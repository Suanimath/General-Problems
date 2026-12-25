// Outward fixed-point intervals. No floating rounding mode assumption.
// All proof decisions use signed integers. Requires C++20 arithmetic right shift.
#pragma once
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <limits>
#include <stdexcept>
using i64=std::int64_t;
using i128=__int128;
inline i64 checked(i128 a){
    if(a>std::numeric_limits<i64>::max()||a<std::numeric_limits<i64>::min())
        throw std::overflow_error("fixed-point interval");
    return i64(a);
}
inline i128 down_ratio(i128 p,i64 q){ // q>0, |p|<=2^126
    return p>=0 ? p/q : -((-p+q-1)/q);
}
inline i64 isqrt128(i128 x){
    if(x<0)throw std::domain_error("negative square root");
    i64 b=i64(std::sqrt(static_cast<long double>(x)));
    while(i128(b)*b>x)--b;
    while(i128(b+1)*(b+1)<=x)++b;
    return b;
}
template<int K> struct Box {
    static_assert(K>=1&&K<=60);
    static constexpr i64 S=i64(1)<<K;
    i64 l,h;
    Box(int a=0):l(checked(i128(a)*S)),h(l){}
    Box(i64 a,i64 b):l(a),h(b){
        if(l>h) throw std::domain_error("empty interval");
    }
    static Box rational(int a,int b){
        return {checked(down_ratio(i128(a)*S,b)),checked(-down_ratio(-i128(a)*S,b))};
    }
    static Box load(const i64*x){return {x[0],x[1]};}
    friend Box operator+(Box x,Box y){return {checked(i128(x.l)+y.l),checked(i128(x.h)+y.h)};}
    friend Box operator-(Box x,Box y){return {checked(i128(x.l)-y.h),checked(i128(x.h)-y.l)};}
    friend Box operator-(Box x){return {checked(-i128(x.h)),checked(-i128(x.l))};}
    friend Box operator*(Box x,Box y){
        i128 a=i128(x.l)*y.l,b=i128(x.l)*y.h,c=i128(x.h)*y.l,d=i128(x.h)*y.h;
        return {checked(std::min(std::min(a,b),std::min(c,d))>>K),
                checked(-((-std::max(std::max(a,b),std::max(c,d)))>>K))};
    }
    friend Box sq(Box x){
        i128 a=i128(x.l)*x.l,b=i128(x.h)*x.h;
        return {x.l<=0&&x.h>=0?0:checked(std::min(a,b)>>K),checked(-((-std::max(a,b))>>K))};
    }
    friend Box operator/(Box x,Box y){
        if(y.l<=0)throw std::domain_error("division by nonpositive");
        return {checked(down_ratio(i128(x.l)*S,x.l<0?y.l:y.h)),
                checked(-down_ratio(-i128(x.h)*S,x.h>0?y.l:y.h))};
    }
    friend Box root(Box x){
        i64 b=isqrt128(i128(x.h)*S);
        return {isqrt128(i128(x.l)*S),b+(i128(b)*b<i128(x.h)*S)};
    }
    friend i64 mag(Box x){return std::max(checked(-i128(x.l)),x.h);}
    double small()const{return double(l)/S;}
    double big()const{return double(h)/S;}
};
