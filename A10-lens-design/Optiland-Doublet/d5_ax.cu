// Axial ring-pair necessary conditions, after subtracting paraxial image height.
// One shared image variable J=D-(z+(1-z)*d)/F per compact box.
// Rejecting a ring does not rely on knowing a centroid in advance.
struct GAxis {
    I defoc,ref0,ref1,prev0,prev1;
    bool have;
    DX void init(Gap&r){
        defoc=r.D-(r.z+(one()-r.z)*r.d)/r.F;
        have=false;
    }
    __device__ int node(Gap&r,const double*rad,int k,int ring){
        I m=r.at(9+k),q=m-one(),c=r.c,b=r.b[k];
        I p=r.at(159+16*k+ring),H0=r.at(207+16*k+ring);
        I A=r.incoming(p,H0),R=r.sigma[k],w0=loadI(rad+3*ring);
        I rho=sq(w0),v=p+c*A;
        I L=rho*sq(v);
        if(L.a>1.)return 25;
        if(!(L.b<1.))return 0;
        I delta=root(one()-L),gamma=root(sq(m)-L),w=root(one()-rho*sq(p));
        I den=one()-rho*p*v+w*delta;
        if(!(den.a>0.))return 0;
        I e=A*(L*(inverse(one()+delta)-inverse(m+gamma))
                 +(gamma-delta)*(rho*p*v-(one()-w)*(one()-delta))/den);
        I dp=p-r.at(3+k),de=r.incoming(dp,H0-r.at(k));
        I ep=dp-c*(q*de+e),ea=m*de+e;
        I P=p-c*(q*A+e),B=m*A+e;
        I d=r.d+r.dev[k],E=r.E[k];
        I q0=(one()-r.v)*ep-r.x*ea;
        I U=meet((one()-r.v)*P-r.x*B,(d-(r.Ac-c)-r.dev[k]*r.v)*m*b+q0);
        if(!U.valid())return -25;
        I h=rho*sq(U);
        if(h.a>1.)return 26;
        if(!(h.b<1.&&E.nz()))return 0;
        I w2=sq(m)-rho*sq(P);
        if(w2.a<=0.)return 0;
        I a=root(w2),u=root(sq(m)-h),t=root(one()-h);
        I den2=sq(m)-rho*P*U+a*u;
        if(!(den2.a>0.))return 0;
        I S=-(h*(inverse(one()+t)-inverse(m+u)))/m
              -(u-t)*(rho*P*U-(m-a)*(m-u))/(m*den2);
        I dep=(ep+q*q0)/m+S*(P-U);
        I out=meet(-b*E+dep,U+(inverse(m)+S)*(P-U));
        if(!out.valid())return -26;
        if(!out.nz())return 0;
        I a0=ea/m+S*B+dep/E;
        I b0=ep/m+S*P+d*dep/E;
        I Z=-a0/out,V=-b0/out;
        if(k!=1){
            I dm=m-r.m;
            Z=Z+(R-r.u-dm*r.Ac)/(E*r.F);
            V=V-dm*d*r.lam/(E*r.F);
        }
        I tol=r.ib*root(I(.004300650000000001)*I(9.)/(I(2500.)*I(rad[3*ring+2])*rho*sq(out)));
        Z=Z+sym(tol);
        if(!Z.valid()||!V.valid())return -27;
        if(!narrow(defoc,Z*r.z+V*(one()-r.z)))return 27;
        if(!absorb(r.z,Z-V,defoc-V))return 28;
        I a1=Z+inverse(r.F),a2=V+r.d/r.F;
        if(!narrow(r.D,a1*r.z+a2*(one()-r.z)))return 29;
        if(!absorb(r.z,a1-a2,r.D-a2))return 30;
        if(!above(a1-a2-I(60.)*r.ib,a2,r.z))return 31;
        if(have){
            if(!absorb(r.z,(Z-ref0)-(V-ref1),ref1-V))return 32;
            if(!absorb(r.z,(Z-prev0)-(V-prev1),prev1-V))return 33;
        }else{ref0=Z;ref1=V;have=true;}
        prev0=Z;prev1=V;
        return 0;
    }
};
extern "C" __global__ void axis5(const double*table,const double*rad,double*boxes,
          int*code,int count,int rings,double*saved){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count || code[i]!=0)return;
    double *row=boxes+12*i;
    Gap p;p.init(row,table);
    int a=p.para(1);
    if(a){code[i]=a;return;}
    GAxis ax;ax.init(p);
    for(int l=0;l<rings&&!a;l++){
        int h=l==0?3:l==1?15:l==2?10:l==3?6:l==4?12:l==5?8:l==6?14:l==7?1:(l<10?2*(l-8):l==10?4:l==11?5:l==12?7:l==13?9:l==14?11:13);
        for(int u=0;u<3&&!a;u++){
            int k=u==0?1:u==1?0:2;
            a=ax.node(p,rad,k,h);
        }
        if(!a&&(l==0||l==1||l==3))a=p.para(1);
    }
    if(!a)a=p.para(2);
    if(!a){
        p.write(row);storeI(saved+2*i,ax.defoc);
        if(!ax.defoc.valid()&&isfinite(p.D.b))a=-28;
    }
    code[i]=a;
}
