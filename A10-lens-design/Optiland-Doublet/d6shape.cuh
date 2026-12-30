    // Shape terms are linear in (1,y,X,W) in the shifted coordinates.
    // In (L,Y) use the same rows, without shifting, for direct recovery.
    double tgoal,zgoal,kz,kt;
    __device__ void shapeWeight(const double*o,const double*base,const double*g,const double H[3][3],bool same){
        tgoal=o[6]*g[4]/(f*base[4])*(same?1.:AF_T2);
        zgoal=o[2]*f*(base[4]-1.)/(g[4]-1.);
        kz=sqrt(AF_BCURVE*H[2][2]);
        kt=sqrt(AF_BTHICK*H[1][1]);
    }
    __device__ double tguide()const{return tgoal*(1.-m-B*zgoal);}
    __device__ void shapeGram(double H[3][3])const{
        double z[2][3]={{0.,-kz*zgoal,kz},{-kt*tguide(),kt,0.}};
        for(int i=0;i<3;i++)for(int j=0;j<3;j++)H[i][j]+=z[0][i]*z[0][j]+z[1][i]*z[1][j];
    }
    DHD void shapeRows(const double*g,const double*tgt,double z[6][3]){
        double a[4][3];
        Matrix6 d=front(g[1]);
        double B0=d.a-gap*d.c,h=(-d.c-1.)/(g[4]-1.),k=g[4]*h;
        for(int i=0;i<=2;i+=2){
            Matrix6 p=front(g[i]);
            double n=g[3+i],e=1./g[4]-1./n,r=n-1.;
            double l=1.+r*k/n;
            a[i][0]=l*(p.a-gap*p.c)+B0*p.c-tgt[i];
            a[i+1][0]=l*(p.b-gap*p.d)+B0*p.d-tgt[i+3];
            a[i][1]=-e*p.c;a[i][2]=r*e*p.a;
            a[i+1][1]=-e*p.d;a[i+1][2]=r*e*p.b;
        }
        double t1=tan(.026179938779914943),t2=tan(.052359877559829887);
        double s=sqrt(AF_SECOND/3.),w[2]={6.25*sqrt(.5)/f,sqrt((t1*t1+t2*t2)/3.)};
        for(int i=0;i<2;i++)for(int j=0;j<3;j++){
            z[i][j]=(a[i][j]-a[i+2][j])*w[i];
            z[i+2][j]=(a[i][j]+a[i+2][j])*s*w[i];
        }
        z[4][0]=-kz*(1.+gap*zgoal)*k;z[4][1]=-kz*zgoal;z[4][2]=kz;
        z[5][0]=kt*(gap*k-tgoal*(1.-h-d.a*zgoal));z[5][1]=kt;z[5][2]=0.;
    }
    DHD void shapePoly(const double*g,const double*tgt,double*N,double*D){
        double h=y,w[6][3],v[6][3];
        y=h-AF_RANGE;shapeRows(g,tgt,w);
        y=h+AF_RANGE;shapeRows(g,tgt,v);
        y=h;
        for(int i=0;i<6;i++)for(int k=0;k<3;k++){
            double x=w[i][k],u=v[i][k];w[i][k]=.5*(u+x);v[i][k]=.5*(u-x);
        }
        double c[6][6][3];
        for(int i=0;i<6;i++)for(int j=i+1;j<6;j++){
            double *p=c[i][j];
            p[0]=fma(w[i][1],w[j][2],-w[j][1]*w[i][2]);
            p[1]=w[i][1]*v[j][2]+v[i][1]*w[j][2]-w[j][1]*v[i][2]-v[j][1]*w[i][2];
            p[2]=fma(v[i][1],v[j][2],-v[j][1]*v[i][2]);
            for(int r=0;r<3;r++)for(int s=0;s<3;s++)D[r+s]+=p[r]*p[s];
        }
        for(int i=0;i<4;i++)for(int j=i+1;j<5;j++)for(int k=j+1;k<6;k++){
            double t[4]={};
            for(int a=0;a<3;a++){
                t[a]+=w[i][0]*c[j][k][a]-w[j][0]*c[i][k][a]+w[k][0]*c[i][j][a];
                t[a+1]+=v[i][0]*c[j][k][a]-v[j][0]*c[i][k][a]+v[k][0]*c[i][j][a];
            }
            if(k<4)t[3]=0.; // all three physical derivatives span at most two dimensions
            for(int r=0;r<4;r++)for(int s=0;s<4;s++)N[r+s]+=t[r]*t[s];
        }
    }
    DHD int profileExit(const double*g,const double*tgt,bool self){
        double center=y,D[5]={},N[7]={};
        shapePoly(g,tgt,N,D);
        double der[10]={},roots[10],maxc=0.;
        for(int i=0;i<7;i++)for(int j=0;j<5;j++)if(i!=j)der[i+j-1]+=(i-j)*N[i]*D[j];
        for(int i=0;i<10;i++)maxc=fmax(maxc,fabs(der[i]));
        if(!(maxc>1.e-95))return 0;
        for(int i=0;i<10;i++)der[i]/=maxc;
        int nr=exteriorRoots(der,roots);
        for(int j=0;j<nr;j++){
            double u=roots[j];
            for(int l=0;l<2;l++){
                double t=der[9],p=0.;
                for(int k=8;k>=0;k--){p=t+u*p;t=t*u+der[k];}
                if(fabs(p)>1.e-16&&fabs(t/p)<1.e-6)u-=t/p;
            }
            y=center+u*AF_RANGE;
            if(!(fabs(y)<14.&&fabs(u)<=1.00000001))continue;
            Matrix6 p=front(g[1]);B=p.a;m=(-p.c-1.)/(g[4]-1.);
            if(!(fabs(B)>1.e-8))continue;
            double h[3][3],v[4][3];
            gramExit(g,tgt,v,h);shapeGram(h);
            double yy=h[2][2],yl=h[2][1],ll=h[1][1],ye=h[2][0],le=h[1][0];
            double det=fma(yy,ll,-yl*yl);
            if(!(det>0.&&det>1.e-12*yy*ll))continue;
            double L=(yl*ye-yy*le)/det,Y=(yl*le-ll*ye)/det;
            double loss=kz*kz*(Y-zgoal*L)*(Y-zgoal*L)+kt*kt*(L-tguide())*(L-tguide());
            for(int i=0;i<2;i++){
                double p1=v[i][0]+L*v[i][1]+Y*v[i][2];
                double p2=v[i+2][0]+L*v[i+2][1]+Y*v[i+2][2];
                double a=tan(.026179938779914943),b=tan(.052359877559829887);
                double w=i?(a*a+b*b)/3.:.5*(6.25/f)*(6.25/f);
                loss+=w*((p1-p2)*(p1-p2)+AF_SECOND*(p1+p2)*(p1+p2)/3.);
            }
            double d=evalsg(D,4,u),n=evalsg(N,6,u),e=fabs(loss-n/d);
            if(!(d>0.&&e<1.e-18+1.e-6*loss&&fabs(evalsg(der,9,u))<5.e-10))continue;
            r.conditioning=fmin(r.conditioning,det/(yy*ll));
            add(L,Y,g,tgt,self);
        }
        return nsol;
    }
