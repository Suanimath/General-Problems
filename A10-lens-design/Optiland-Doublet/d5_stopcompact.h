// Four d-line shape parameters fixed. Units are 1/c2, not f.
// v=t2*c2/m_d, a=c4/c2 and q=(f*c2)^(-1). Then q=-Z-(m-1)*a*(B+v*Z).
// A chief ray entering the first vertex does not depend on incident pupil radius.
DX I absCompact5(I x){
    if(x.a>=0.)return x;
    if(x.b<=0.)return -x;
    return I(0.,fmax(-x.a,x.b));
}
struct ChiefShape5{
    I x2,p2,x3,p3,w3,L3,j2,j3;
    DX bool incoming(I H,I W,I la,I N,I M,I s){
        I o(1.);
        j2=(o+H)*s;
        if(!(sq(j2).b<1.&&sq(s).b<sq(N).a))return false;
        I z=root(sq(N)-sq(s)),e=root(sq(N)-sq(j2)),l=root(o-sq(j2));
        x2=(z*j2-s*e)/sq(N);
        p2=s+x2*(e-l);
        j3=la*j2+(o-la+la*W)*p2;
        if(!(sq(p2).b<1.&&sq(j3).b<1.))return false;
        I y=root(o-sq(p2)),g=root(o-sq(j3)),h=root(sq(M)-sq(j3));
        x3=(y*j3-p2*g)/la;
        p3=p2-(h-g)*la*x3;
        if(sq(p3).b>=sq(M).a)return false;
        w3=root(sq(M)-sq(p3));L3=(j3-p3)/la;
        return p3.valid()&&x3.valid()&&L3.valid()&&w3.valid();
    }
    DX bool bound(I la,I m,double& tmax,double& vmax)const{
        if(x3.nz()){
            const I lim=inverse(absCompact5(x3));
            if(lim.valid())tmax=fmin(tmax,lim.b);
        }
        if(!p3.nz())return true;
        const I ell=(w3+absCompact5(p3))/la,along=p3.a>0.?L3:-L3;
        const I v=(ell-along)/(m*absCompact5(p3));
        if(!v.valid())return false;
        vmax=fmin(vmax,v.b);
        return true;
    }
};
struct Compact5{
    I R,H,la,W,n,m,B[3],Z[3],U[3],nm[3],cross[3];
    ChiefShape5 chief[3];
    DX bool init(const double*T,const double*F,const double*G,I s){
        const I o(1.);
        R=T[0];H=T[1];la=T[2];W=T[3];n=F[1];m=G[1];
        if(!(H.a>0.&&la.a>0.&&W.a>=0.&&R.a>=0.))return false;
        for(int l=0;l<3;l++){
            const I N(F[l]),M(G[l]),a=N-o;
            const I x=-R*a,h=o+H*x/N;
            U[l]=x+a*h;B[l]=h+W*U[l];
            Z[l]=U[l]-(M-o)*la*B[l];
            cross[l]=m/M;nm[l]=M-o;
            if(!chief[l].incoming(H,W,la,N,M,s))return false;
        }
        cross[1]=o;
        return U[1].a>0.;
    }
    DX I height(int l,I v)const{return B[l]+v*cross[l]*Z[l];}
    DX I power(int l,I v,I t)const{return -(Z[l]+t*nm[l]*height(l,v));}
    DX int bounds(double*w)const{
        const I o(1.);
        double vmax=INFINITY,tmax=INFINITY;
        for(int i=0;i<3;i++){
            const ChiefShape5& h=chief[i];
            if(!h.bound(la,m,tmax,vmax))return 92;
            w[4+3*i]=absCompact5(h.p3).a;
            w[5+3*i]=absCompact5(h.x3).a;
            w[6+3*i]=h.L3.a;
        }
        if(!isfinite(tmax)||!isfinite(vmax))return 93;
        if(!(vmax>0.&&tmax>0.))return 1;
        I maxA=absCompact5(height(1,I(0.,vmax)));
        I qmax=absCompact5(Z[1])+(m-o)*I(tmax)*maxA;
        I qmin=I(6.24989)/I(101.);
        w[0]=vmax;w[1]=tmax;w[2]=qmin.a;w[3]=qmax.b;
        if(!(qmax.valid()&&qmax.b>qmin.a))return 94;
        return 0;
    }
};
#ifdef __CUDACC__
extern "C" __global__ void compact_5(const double*T,const double*cat,const int*pairs,const double*ang,
     int count,int*status,double*result){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count)return;
#else
extern "C" void compact_5(const double*T,const double*cat,const int*pairs,const double*ang,
     int count,int*status,double*result){
    for(int j=0;j<count;j++){
#endif
        Compact5 data;
        if(!data.init(T,cat+3*pairs[2*j],cat+3*pairs[2*j+1],loadI(ang+8)))status[j]=91;
        else status[j]=data.bounds(result+13*j);
#ifndef __CUDACC__
    }
#endif
}
