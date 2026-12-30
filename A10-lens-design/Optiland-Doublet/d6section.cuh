    // Two sections of the d focal locus. Hold system Petzval power
    // or the last-vertex focal distance. L(z) = u(z)/v(z), Y=z L.
    // Reject poles. Each ordinary stationary point solves a quartic.
    DHD void sectionStationary(const DHRef &ref,const double*g,const double*target,
                         const double H[3][3],bool rear,bool self){
        double v0=ref.M.a*(self?1.:AF_POST);
        double d=(ref.P*f*(self?1.:AF_PETZ)-(1.-1./g[1])*(x-y))/eta;
        double S=1.-eta+eta*m,J=eta*B;
        double a=rear?B-v0:-(m+B*d);
        if(fabs(a)<1.e-13)return;
        double U[3][3]={{rear?S:-S*d,rear?J:S-J*d,rear?0.:J},
                         {a*(1.-m),-a*B,0.},{0.,a*(1.-m),-a*B}};
        double N[5]={},G[5]={};
        for(int i=0;i<3;i++)for(int j=0;j<3;j++){
            double t=0.;
            for(int b=0;b<3;b++)for(int c=0;c<3;c++)t=fma(H[b][c]*U[b][i],U[c][j],t);
            N[i+j]+=t;
        }
        for(int i=0;i<5;i++)for(int j=0;j<3;j++)
            if(i!=2*j)G[i+j-1]=fma((i-2*j)*U[0][j],N[i],G[i+j-1]);
        double scale=0.;for(int i=0;i<5;i++)scale=fmax(scale,fabs(G[i]));
        if(!(scale>1.e-36))return;
        for(int i=0;i<5;i++)G[i]/=scale;
        for(int side=0;side<2;side++){
            double c[5],roots[5],dir=side?-9.:9.,k=1.;
            for(int i=0;i<5;i++){c[i]=k*G[i];k*=dir;}
            int n=isolate4sg(c,roots);
            for(int j=0;j<n;j++){
                double z=dir*roots[j];
                double p=1.,norm=0.;
                for(int h=0;h<4;h++){
                    double e=G[4],der=0.;
                    for(int i=3;i>=0;i--){der=fma(der,z,e);e=fma(e,z,G[i]);}
                    if(!(fabs(der)>1.e-18&&fabs(e)<1.e-4*fabs(der)))break;
                    z-=e/der;
                }
                for(int h=0;h<5;h++){norm+=fabs(G[h]*p);p*=z;}
                if(!(fabs(evalsg(G,4,z))<1.e-8*(norm+1.e-18)&&fabs(z)<9.))continue;
                bool dup=false;
                for(int b=0;b<nsol;b++)dup|=fabs(sol[b][2]-z)<1.e-10;
                if(dup)continue;
                double v=(S+J*z)*(rear?1.:z-d);
                if(!(fabs(v)>1.e-14))continue;
                double L=(a/v)*(1.-m-B*z);
                int count=nsol;
                add(L,L*z,g,target,self);
                if(nsol>count){
                    const double *out=sol[count];
                    double err=rear?out[7]-v0:out[2]-out[3]-d;
                    if(!(fabs(err)<2.e-9))nsol=count;
                }
            }
        }
    }
