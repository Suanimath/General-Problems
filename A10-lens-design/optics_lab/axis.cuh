// Local partial derivatives of MTF, not of the score. The original
// pupil6/back6 data path is left in place to verify the recombination.
KERNEL void xAxis(const Totals*T,const Ref*r,int n,Back*adj,int j,int*bad){
    for(int k=0;k<12;k++){Back u={};u.e=T[k].e;u.reg=shift6(r,k);adj[k]=u;}
    for(int f=0;f<4;f++){
        double re=0.,im=0.,x[3],y[3],dx[3],dy[3];
        for(int w=0;w<3;w++){
            int k=3*f+w;Back& u=adj[k];
            if(!(u.e>1.e-22)){++*bad;return;}
            double lag=lag6(r[k],j,n),t=lag-floor(lag);
            u.sgn[j]=width6(r[k],j)<0.?1.:-1.;
            u.mix[j]=t;
            const auto &a=T[k].z[2*j],&b=T[k].z[2*j+1];
            dx[w]=(b.x-a.x)/u.e;dy[w]=(b.y-a.y)/u.e;
            x[w]=a.x/u.e+t*dx[w];y[w]=a.y/u.e+t*dy[w];
            re+=x[w]/3.; im+=y[w]/3.;
        }
        double m=hypot(re,im);
        if(!(m>1.e-12&&m<=1.+1.e-10)){++*bad;return;}
        double c=1./(3.*m);
        for(int w=0;w<3;w++){
            int k=3*f+w;Back& u=adj[k];
            u.x[j]=c*re/u.e;u.y[j]=c*im/u.e;
            u.energy=-2.*c*(re*x[w]+im*y[w])/u.e;
            double shift=-lag6(r[k],j,n)/width6(r[k],j)*c*(re*dx[w]+im*dy[w]);
            if(j)u.dXw=shift;
            else{
                u.dYw=shift;
                double d=-40.*PI*c*(-re*y[w]+im*x[w]);
                u.dY+=d;adj[3*f+1].dY-=d;
            }
        }
    }
}

// The mechanical equalities have been eliminated. Solve the remaining
// small dual QP with cyclic coordinate ascent. Accept only physical replay.
KERNEL void xProject(const double* gram,const double* rhs,int n,int iters,
                     double* solution,double* detail){
    int i=blockIdx.x;
    double v[18]={};
    rhs+=i*n;
    int count=0;
    for(int k=0;k<iters;k++){
        ++count;
        double peak=0.;
        for(int p=0;p<n;p++){
            double d=gram[p*n+p];
            if(!(d>1.e-25))continue;
            double r=rhs[p];
            for(int j=0;j<n;j++)r-=gram[p*n+j]*v[j];
            double y=fmax(0.,v[p]+r/d);
            peak=fmax(peak,fabs(y-v[p])*d);
            v[p]=y;
        }
        if(peak<2.e-13)break;
    }
    double worst=0.,comp=0.;
    for(int p=0;p<n;p++){
        solution[i*n+p]=v[p];
        double r=rhs[p];
        for(int j=0;j<n;j++)r-=gram[p*n+j]*v[j];
        worst=fmax(worst,r);
        comp=fmax(comp,fabs(r*v[p]));
    }
    detail[3*i]=count;
    detail[3*i+1]=worst;
    detail[3*i+2]=comp;
}
