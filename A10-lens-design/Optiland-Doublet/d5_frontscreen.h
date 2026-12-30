// Enclose the 3 degree d chief in meridional (P,J) coordinates.
// Return 4 only when Snell is impossible, 5 for certain distortion.
struct Chief5{
    I p,h;
    DX int trace(const Frame5& L,I sine,I r){
        const I one(1.);
        I n(L.F[1]),m(L.G[1]),j=(one+n*r/(n-one))*sine;
        p=sine;
        I d2(0.),d3(0.),l3(0.);
        for(int i=1;i<4;i++){
            I a=i==1?n:i==2?one:m,b=i==2?m:one;
            I ii=sq(a)-sq(j),oo=sq(b)-sq(j),vv=sq(a)-sq(p);
            if(ii.b<0.||oo.b<0.||vv.b<0.)return 4;
            if(ii.a<=0.||oo.a<=0.||vv.a<=0.)return 99;
            I e=root(ii),u=root(oo),w=root(vv);
            // Residual relative to the paraxial refraction. The
            // rationalized corrections are zero to second order.
            I x=sq(a-b)*sq(j)/(a*b-sq(j)+e*u);
            I y=(a-b)*(a*sq(j)*(inverse(a+e)+inverse(b+u))-sq(p)*(a+b)/(a+w))/(e+u);
            I corr=(j*y-p*x)/sq(a);
            if(i==1){
                d2=corr;
                p=L.v[2]*sine+d2;
                l3=(L.dist[1]-inverse(L.c[1]))*d2;
                j=(L.v[2]+L.c[2]*L.b[2])*sine+d2+L.c[2]*l3;
            }else if(i==2){
                d3=d2-(m-one)*L.c[2]*l3+corr;
                p=L.v[3]*sine+d3;
                I l4=m*l3-corr/L.c[2]+L.dist[2]*d3;
                j=(L.v[3]+L.c[3]*m*L.b[3])*sine+d3+L.c[3]*l4;
                h=l4/m;
            }else{
                I d4=d3+(m-one)*L.c[3]*h+corr;
                p=L.D*sine+d4;
                h=sine+h-corr/L.c[3]+L.A*d4;
            }
        }
        I v=one-sq(p);
        if(v.b<0.)return 4;
        if(v.a<=0.||!h.valid()||!p.valid())return 99;
        return 0;
    }
    DX int dist(I sine,I cosine,I defocus)const{
        I v=(h+p*defocus)*cosine/(sine*root(I(1.)-sq(p)));
        return v.valid()&&(v.a>1.005000002||v.b<.994999998)?5:0;
    }
};
DFRAME int front_test5(const double* P,const double* F,const double* G,
             const double* radius,const double* angles,const double* nodes,int np,
             double* spec,int steps,int used,int fields,double limit,double* save){
    FrontBand5 M;Frame5 L;
    M.init(P,F,G);
    I r=loadI(spec),w=loadI(spec+2),f=loadI(spec+4);
    int flag=M.crop(r,w,f,steps);
    if(flag>0)return flag;
    put5(spec,r);put5(spec+2,w);put5(spec+4,f);
    if(used==0)return 0;
    if(!L.fromfront(M,r,w,F,G))return 92;
    if((f*L.dist[0]).b<1.99999999||(f*L.dist[2]).b<1.99999999)return 3;
    Chief5 chief;
    I sine=loadI(angles+8),cosine=loadI(angles+10);
    int ch=chief.trace(L,sine,r);
    if(ch==4)return 4;
    I x,v;
    if(!L.axis(1,loadI(radius),f,v,x)||!v.nz())return 93;
    double guess=-midpoint5(x)/midpoint5(v);
    Gram5 g;g.empty();
    for(int j=0;j<used;j++){
        I rad=loadI(radius+3*j),wt(radius[3*j+2]);
        for(int k=0;k<3;k++){
            I slope,image;
            if(!L.axis(k,rad,f,slope,image))return 93;
            g.add(wt,image+slope*I(guess),slope);
        }
        if(j==2||j==6||j==used-1){
            double lb=g.lower();
            save[0]=lb;
            if(lb>limit)return 6+(j>2)+(j>6);
            if(!ch&&g.valid()&&g.C.a>0.){
                I loc=I(guess)-g.B/g.C;
                double err=root(I(limit)*I(9.)/(I(2500.)*g.C)).b;
                I defocus=loc+I(-err,err);
                put5(save+2,defocus);
                if(chief.dist(sine,cosine,defocus))return 5;
            }
        }
    }
    if(!g.valid()||g.C.a<=0.)return 94;
    I alpha(guess-midpoint5(g.B)/midpoint5(g.C));
    I da=alpha-I(guess);
    g.A=g.A+I(2.)*g.B*da+g.C*sq(da);
    g.A.a=fmax(0.,g.A.a);
    g.B=g.B+g.C*da;
    save[1]=g.lower();
    if(save[1]>limit)return 9;
    for(int h=0;h<fields;h++){
        Pupil5 d;
        if(!rayset5(d,L,angles+4*(2-h),nodes,np,makejet5(inverse(f)),I(f.a),alpha,0,1))return 96;
        d.into(g);save[1]=g.lower();
        if(save[1]>limit)return 10+h;
    }
    return 0;
}
#ifdef __CUDACC__
extern "C" __global__ void front_grid(const double* P,const double* cat,const int* pairs,const double* rad,
       const double* ang,const double* nodes,int np,double* spec,int count,int steps,int used,int fields,
       double limit,int *flags,double* save){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(j>=count)return;
#else
extern "C" void front_grid(const double* P,const double* cat,const int* pairs,const double* rad,
       const double* ang,const double* nodes,int np,double* spec,int count,int steps,int used,int fields,
       double limit,int *flags,double* save){
    for(int j=0;j<count;j++){
#endif
    flags[j]=front_test5(P,cat+3*pairs[2*j],cat+3*pairs[2*j+1],rad,ang,nodes,np,
                     spec+6*j,steps,used,fields,limit,save+4*j);
#ifndef __CUDACC__
    }
#endif
}
