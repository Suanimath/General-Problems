    DX bool make(const Matrix5& M,I C,const double *F0,const double *G0){
        const I one(1.);I k,z;
        if(!M.thickness(C,k,z,A)||!A.nz())return false;
        F=F0;G=G0;
        I m=M.m,n=M.n;
        c[0]=M.R*C;c[1]=C;c[2]=M.la*C;c[3]=-(one+z)/((m-one)*A);
        dist[0]=M.H/C;dist[1]=M.W/C;dist[2]=k*m;dist[3]=A;
        a[0]=one;b[0]=I(0.);u[0]=I(0.);v[0]=one;
        I x=-(n-one)*c[0],h=dist[0]/n;
        a[1]=one+h*x;b[1]=h;u[1]=x;v[1]=one;
        a[2]=M.B;b[2]=M.b/C;u[2]=M.U*C;v[2]=one+h*(n-one)*C;
        a[3]=A;b[3]=b[2]+k*M.v;u[3]=z;v[3]=M.v;
        D=v[3]-(z+one)*b[3]/A;
        om[0]=x/n;et[0]=one/n-one;
        om[1]=u[2]-x/n;et[1]=v[2]-one/n;
        om[2]=z/m-u[2];et[2]=M.v/m-v[2];
        om[3]=-one-z/m;et[3]=D-v[3]/m;
        for(int i=0;i<4;i++)if(!c[i].valid()||!dist[i].valid()||!om[i].valid()||!et[i].valid())return false;
        return A.valid()&&D.valid();
    }
