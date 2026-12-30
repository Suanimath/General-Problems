    // Profile out the entire rear element at a fixed gap. The residual
    // norm is a ratio of two sums of squared minors. Each minor is a
    // quadratic in y because the top-degree columns span only two rows.
    DHD void minors(const double*g,const double*tgt,double*rq){
        double a[4][3],z[4][3];
        Matrix6 md=front(g[1]);
        double B0=md.a-gap*md.c,h=(-md.c-1.)/(g[4]-1.);
        for(int i=0;i<=2;i+=2){
            Matrix6 p=front(g[i]);
            double n=g[3+i],e=1./g[4]-1./n,r=n-1.;
            double l=1.+r*h*g[4]/n;
            // Rear variables are X=L-g*n_d*h, W=Y+n_d*h.
            a[i][0]=l*(p.a-gap*p.c)+B0*p.c-tgt[i];
            a[i+1][0]=l*(p.b-gap*p.d)+B0*p.d-tgt[i+3];
            a[i][1]=-e*p.c;a[i][2]=r*e*p.a;
            a[i+1][1]=-e*p.d;a[i+1][2]=r*e*p.b;
        }
        const double t1=tan(.026179938779914943),t2=tan(.052359877559829887);
        double s=sqrt(AF_SECOND/3.),w[2]={6.25*sqrt(.5)/f,sqrt((t1*t1+t2*t2)/3.)};
        for(int i=0;i<2;i++)for(int j=0;j<3;j++){
            z[i][j]=(a[i][j]-a[i+2][j])*w[i];
            z[i+2][j]=(a[i][j]+a[i+2][j])*s*w[i];
        }
        double cross[4][4];
        int k=0;
        for(int i=0;i<4;i++)for(int j=i+1;j<4;j++){
            rq[k++]=cross[i][j]=fma(z[i][1],z[j][2],-z[i][2]*z[j][1]);
        }
        for(int i=0;i<2;i++)for(int j=i+1;j<3;j++)for(int l=j+1;l<4;l++)
           rq[k++]=z[i][0]*cross[j][l]-z[j][0]*cross[i][l]+z[l][0]*cross[i][j];
    }
    DHD int profileExit(const double*g,const double*tgt,bool self){
        double center=y,vals[3][10],D[5]={},N[5]={};
        for(int j=0;j<3;j++){
           y=center+AF_RANGE*(j-1);minors(g,tgt,vals[j]);
        }
        for(int k=0;k<10;k++){
            double c=vals[1][k],b=.5*(vals[2][k]-vals[0][k]),a=.5*(vals[2][k]+vals[0][k])-c;
            double*coef=k<6?D:N;
            coef[0]+=c*c;coef[1]+=2.*b*c;coef[2]+=b*b+2.*a*c;
            coef[3]+=2.*a*b;coef[4]+=a*a;
        }
        double der[7]={},roots[7],maxc=0.;
        for(int i=0;i<5;i++)for(int j=0;j<5;j++)if(i!=j)
            der[i+j-1]+=(i-j)*N[i]*D[j];
        for(int i=0;i<7;i++)maxc=fmax(maxc,fabs(der[i]));
        if(!(maxc>1.e-95))return 0;
        for(int i=0;i<7;i++)der[i]/=maxc;
        int nr=exteriorRoots(der,roots);
        for(int j=0;j<nr;j++){
            double u=roots[j];
            for(int l=0;l<2;l++){
                double t=der[6],p=0.;
                for(int k=5;k>=0;k--){p=t+u*p;t=t*u+der[k];}
                if(fabs(p)>1.e-16&&fabs(t/p)<1.e-6)u-=t/p;
            }
            y=center+u*AF_RANGE;
            if(!(fabs(y)<14.&&fabs(u)<=1.00000001))continue;
            Matrix6 p=front(g[1]);B=p.a;m=(-p.c-1.)/(g[4]-1.);
            if(!(fabs(B)>1.e-8))continue;
            double h[3][3],v[4][3];
            gramExit(g,tgt,v,h);
            double yy=h[2][2],yl=h[2][1],ll=h[1][1],ye=h[2][0],le=h[1][0];
            double det=fma(yy,ll,-yl*yl);
            if(!(det>0.&&det>1.e-12*yy*ll))continue;
            double L=(yl*ye-yy*le)/det,Y=(yl*le-ll*ye)/det;
            double loss=0.;
            // Independent check by direct least squares against the ratio.
            for(int i=0;i<2;i++){
                double p1=v[i][0]+L*v[i][1]+Y*v[i][2];
                double p2=v[i+2][0]+L*v[i+2][1]+Y*v[i+2][2];
                double a=tan(.026179938779914943),b=tan(.052359877559829887);
                double w=i?(a*a+b*b)/3.:.5*(6.25/f)*(6.25/f);
                loss+=w*((p1-p2)*(p1-p2)+AF_SECOND*(p1+p2)*(p1+p2)/3.);
            }
            double d=evalsg(D,4,u),n=evalsg(N,4,u),e=fabs(loss-n/d);
            if(!(d>0.&&e<1.e-18+1.e-6*loss&&fabs(evalsg(der,6,u))<5.e-10))continue;
            r.conditioning=fmin(r.conditioning,det/(yy*ll));
            add(L,Y,g,tgt,self);
        }
        return nsol;
    }
