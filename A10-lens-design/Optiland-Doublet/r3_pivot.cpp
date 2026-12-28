// A finite axial ray as coordinates on the constrained lens manifold.
// Include immediately after r3_meritpath.cpp and r3_dispersion.cpp.
namespace pivot {
using meritpath::Family;
using meritpath::Line;
struct Ray {
    Family F;
    double Y[4],H[4],c[4],T[4],L[4],A[4],V[4],D,W;
    MC bool setup(const double*g,const double*z,const double*len){
        if(!F.init(g,z))return false;
        double a=1.,v=0.;
        Y[0]=F.rho;
        for(int j=0;j<3;j++){
            L[j]=len[j]*F.f;
            Y[j+1]=Y[j]+F.p[j]*L[j];
        }
        L[3]=(F.e-Y[3])/F.p[3];
        for(int j=0;j<4;j++){
            if(!(L[j]>0.&&fabs(Y[j])>.00005))return false;
            H[j]=F.sag[j]*Y[j];
            c[j]=F.k[j]/Y[j];
        }
        W=-F.p[3]*F.e;D=0.;
        for(int j=0;j<4;j++){
            double d=F.n[j+1]-F.n[j];
            T[j]=F.w[j]*L[j]+H[j]-(j==3?0.:H[j+1]);
            A[j]=a;
            v-=d*a*c[j];V[j]=v;
            if(j<3)a+=v*T[j]/F.n[j+1];
            W+=-d*H[j]+F.n[j+1]*F.sh[j]*L[j];
            if(j==0||j==2)
                D+=(j?F.D2:F.D1)*(F.sh[j]*L[j]-H[j]+H[j+1]);
        }
        return isfinite(V[3])&&isfinite(W)&&isfinite(D);
    }
    MC void slope(int col,double size,double&fc,double&cw,double&wd){
        // Differentiate the normal by orthogonal projection. These are
        // physical derivatives, including all moving vertex planes.
        double q=F.rho/F.f,dp=0.,dw=0.,dl[4],dc[4],dh[4],dY=0.,da=0.,dv=0.;
        wd=0.;cw=0.;
        for(int j=0;j<4;j++){
            double p=(j==col&&j<3)?q*size:0.,w=-F.p[j]*p/F.w[j];
            double delta=p-dp,ax=w-dw;
            double u=F.p[j]-(j?F.p[j-1]:0.),v=F.w[j]-(j?F.w[j-1]:1.);
            double K=copysign(sqrt(u*u+v*v),F.n[j+1]-F.n[j]);
            double dK=-F.k[j]*delta+(v/K)*ax;
            double dk=-(delta+F.k[j]*dK)/K;
            double db=-(delta+F.sag[j]*(ax+dK))/(K+v);
            dl[j]=j==3?-dY/F.p[j]:(j+3==col?F.f*size:0.);
            dc[j]=(dk-c[j]*dY)/Y[j];
            dh[j]=db*Y[j]+F.sag[j]*dY;
            dY+=p*L[j]+F.p[j]*dl[j];
            wd+=(F.n[j]-F.n[j+1])*dh[j]+F.n[j+1]*(F.sh[j]*dl[j]-w*L[j]);
            if(j==0||j==2)cw+=(j?F.D2:F.D1)*(F.sh[j]*dl[j]-w*L[j]);
            dp=p;dw=w;
        }
        cw+=F.D1*(dh[1]-dh[0])+F.D2*(dh[3]-dh[2]);
        for(int j=0;j<4;j++){
            dv-=(F.n[j+1]-F.n[j])*(da*c[j]+A[j]*dc[j]);
            if(j<3){
                double dt=F.w[j]*dl[j]+dh[j]-dh[j+1];
                if(j==col)dt-=F.p[j]*q*size*L[j]/F.w[j];
                da+=(dv*T[j]+V[j]*dt)/F.n[j+1];
            }
        }
        fc=dv*F.f;
    }
    MC int store(double*out){
        for(int j=0;j<4;j++){
            F.Y[j]={Y[j],0.};F.T[j]={T[j],0.};F.L[j]={L[j],0.};
        }
        if(!F.recover(0.,out,1))return -4;
        out[9]=W;
        return 1;
    }
};
MC double inner(const double*a,const double*b){
    double q=0.;for(int j=0;j<6;j++)q+=a[j]*b[j];return q;
}
MC int solve(const double*g,double*z,double*len,double*out,int mode,int N,double*dbg){
    Ray a;
    // mode 0: hold x and length ratios. mode 1: adjust all 6. mode 2:
    // also prescribe the mixed generating function. Mode 3 uses W only
    // after projecting onto the other two rows at least once.
    for(int it=0;it<=N;it++){
        if(!a.setup(g,z,len))return -1;
        double E[3]={1.+a.V[3]*a.F.f,a.D-z[8],a.W-z[7]};
        double sc[6]={.18,.5,.4,.28*len[0],.55*len[1],.32*len[2]};
        bool third=mode==2||(mode==3&&it>=2);
        if(dbg){if(!it)for(int j=0;j<3;j++)dbg[j]=E[j];dbg[3]=it;}
        if(fabs(E[0])<1.e-11&&fabs(E[1])<1.e-11&&(!third||fabs(E[2])<1.e-11)&&(mode!=3||third))
            return a.store(out);
        if(it==N)return -2;
        if(!mode)sc[0]=sc[3]=sc[4]=sc[5]=0.;
        double U[3][6],step[6]={0.,0.,0.,0.,0.,0.};
        for(int j=0;j<6;j++){
            a.slope(j,sc[j],U[0][j],U[1][j],U[2][j]);
            if(dbg&&!it)for(int i=0;i<3;i++)dbg[4+6*i+j]=U[i][j];
        }
        // Orthogonalize rows, including the inhomogeneous column.
        for(int j=0;j<2+(int)third;j++){
            for(int i=0;i<j;i++){
                double b=inner(U[i],U[j]);
                for(int v=0;v<6;v++)U[j][v]-=b*U[i][v];
                E[j]-=b*E[i];
            }
            double n=sqrt(inner(U[j],U[j]));
            if(!(n>1.e-16))return -3;
            E[j]/=n;
            for(int v=0;v<6;v++){U[j][v]/=n;step[v]-=E[j]*U[j][v];}
        }
        double r=1.;
        for(int j=0;j<6;j++)r=fmax(r,.83*fabs(step[j]));
        if(!isfinite(r))return -3;
        for(int j=0;j<3;j++){
            z[j+2]+=sc[j]*step[j]/r;
            len[j]+=sc[j+3]*step[j+3]/r;
        }
    }
    return -2;
}
MC int start(const double*g,double*z,const double*p,double*len){
    // Initial signs/lengths are computed before any projection.
    double a=.25+.72*p[0],n=g[1],m=g[4];
    double R=(m-1.)*(g[0]-g[2])/((n-1.)*(g[3]-g[5]));
    len[0]=(a-1.)/z[2];
    len[1]=fmin(.12,.18*a*(1.-R)*(1.-R)/R)*(.005+.995*p[1]*p[1]);
    len[2]=.014+.60*p[2];
    return (int)bias::choose(g,z,p,1,nullptr);
}
}
#ifndef __CUDACC__
extern "C" void pivots(const double*g,double*z,const double*s,int N,int mode,int steps,int init,
                         double*len,double*out,int*flag,double*dbg){
    for(int i=0;i<N;i++){
        if(init)pivot::start(g+6*i,z+9*i,s+4*i,len+3*i);
        flag[i]=pivot::solve(g+6*i,z+9*i,len+3*i,out+13*i,mode,steps,dbg+22*i);
    }
}
#endif

