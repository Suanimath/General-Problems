// C16. First derivatives only.  Build as its own translation unit.
// The dual and ABCD primitives match the independent C01 momentum trace.
#include "trace.cpp"

extern "C" int shape5(const double*x,const double*spec,const double*nk,double h,
                      const double*entry,int count,int affine,double*out,double*meta){
    // nk includes air and has eight entries, including the air-air plane at the stop.
    D c[7];
    for(int i=0;i<5;i++)set(c[i+(i>=4)],x[i],i);
    const double nd[8]={1,spec[8],1,spec[9],1,1,spec[10],1};
    Matrix<D> para,chrom;
    D radius;
    for(int i=0;i<6;i++){
        para.advance(c[i]*(nd[i+1]-nd[i]),spec[2+i]/nd[i+1]);
        if(i<4)chrom.advance(c[i]*(nk[i+1]-nk[i]),spec[2+i]/nk[i+1]);
        if(i==3)radius=para.a*(spec[0]/(2*spec[1]));
    }
    if(std::abs(para.a.v)<1.e-12 || std::abs(chrom.a.v)<1.e-12 || std::abs(radius.v)<1.e-12)return 1;
    if(radius.v<0.)radius=radius*(-1.);
    c[6]=(para.c+1./spec[0])/(para.a*(1-nd[6]));
    const D image=para.a*spec[0];
    const D ep=chrom.b/chrom.a,rad=radius/chrom.a;
    const double th=std::tan(h);
    const D scale=affine?rad/rad.v:D(1.);
    const D drift=affine?(ep.v*scale-ep)*th:D(0.);
    put(meta,radius);
    put(meta+6,(scale-1.)*2.); // divergence of the virtual entrance flow
    put(meta+12,image);put(meta+18,c[6]);
    for(int j=0;j<count;j++){
        D X=scale*entry[2*j],Y=scale*entry[2*j+1]+drift;
        D U=0,V=std::sin(h),W=std::cos(h);
        double* row=out+24*j;
        for(int i=0;i<7;i++){
            if(i==4){put(row+12,X);put(row+18,Y);}
            D S=X*X+Y*Y,B=W-c[i]*(X*U+Y*V);
            double n2=nk[i]*nk[i],delta=nk[i+1]*nk[i+1]-n2;
            D disc=B*B-c[i]*c[i]*n2*S;
            if(!(disc.v>0. && disc.v+delta>0. && B.v>0.))return 2;
            D root=sqrt(disc),tau=c[i]*S/(B+root);
            D p=X+tau*U,q=Y+tau*V,z=tau*W;
            if(!(c[i].v*z.v<1.))return 3;
            D mu=delta/(root+sqrt(disc+delta));
            U=U-mu*c[i]*p;V=V-mu*c[i]*q;W=W+mu*(1.-c[i]*z);
            if(!(W.v>0.))return 4;
            D l=((i==6?image:D(spec[2+i]))-z)/W;
            X=p+l*U;Y=q+l*V;
        }
        put(row,X);put(row+6,Y);
    }
    return 0;
}
