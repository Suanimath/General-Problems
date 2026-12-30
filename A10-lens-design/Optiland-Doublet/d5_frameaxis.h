// Weighted least squares. Subtract a point displacement first, then
// minimize over all (unbounded) common sensor positions. A centroid can
// be fitted independently at each field, not at each wavelength.
struct Gram5{
    I A,B,C;
    DX void empty(){A=I(0.);B=I(0.);C=I(0.);}
    DX void add(I w,I x,I p){
        A=A+w*sq(x);B=B+w*x*p;C=C+w*sq(p);
    }
    DX bool valid()const{return A.valid()&&B.valid()&&C.valid();}
    DX double lower()const{
        if(!valid()||C.a<=0.)return 0.;
        I s=I(2500.)*(A-sq(B)/C)/I(9.);
        return s.valid()?fmax(s.a,0.):0.;
    }
};
DX void put5(double*y,I u){y[0]=u.a;y[1]=u.b;}
DX int frame_axis5(const double* P,const double* F,const double* G,
                    const double* radius,const double* spec,double* save,int used,double limit){
    Matrix5 M;Frame5 L;
    M.load(P,F,G);
    I gap;
    if(!M.isolate(gap))return 91;
    I f=loadI(spec);
    put5(save,gap);
    if(!L.make(M,gap,F,G))return 92;
    if(int flag=L.physical(f))return flag;
    I x,v;
    if(!L.axis(1,loadI(radius),f,v,x)||!v.nz())return 93;
    const double guess=-midpoint5(x)/midpoint5(v);
    save[2]=guess;
    Gram5 g;g.empty();save[3]=0.;
    for(int j=0;j<used;j++){
        const I r=loadI(radius+3*j),w(radius[3*j+2]);
        for(int k=0;k<3;k++){
            I slope,image;
            if(!L.axis(k,r,f,slope,image))return 93;
            g.add(w,image+slope*I(guess),slope);
        }
        if(j==2||j==6||j==used-1){
            const double lb=g.lower();
            save[3]=lb;
            if(lb>limit)return 6+(j>2)+(j>6);
        }
    }
    if(!g.valid()||!g.C.nz()||g.C.a<=0.)return 94;
    put5(save+4,g.A);put5(save+6,g.B);put5(save+8,g.C);
    save[10]=guess-midpoint5(g.B)/midpoint5(g.C);
    save[11]=2500./9.*(midpoint5(g.A)-midpoint5(g.B)*midpoint5(g.B)/midpoint5(g.C));
    return 0;
}
#ifdef __CUDACC__
extern "C" __global__ void frame_axis(const double* P,const double* M,const int* pairs,const double* radius,
                        const double *spec,int count,int used,double limit,int *flags,double* save){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count)return;
#else
extern "C" void frame_axis(const double* P,const double* M,const int* pairs,const double* radius,
                        const double *spec,int count,int used,double limit,int *flags,double* save){
    for(int j=0;j<count;j++){
#endif
    flags[j]=frame_axis5(P,M+3*pairs[2*j],M+3*pairs[2*j+1],radius,spec+2*j,save+12*j,used,limit);
#ifndef __CUDACC__
    }
#endif
}

