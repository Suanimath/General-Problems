    I image0[3],power0[3];
    DX bool fromfront(const FrontBand5& L,I r,I w,const double *F0,const double *G0){
        const I one(1.);
        F=F0;G=G0;A=L.A;
        I n=L.n,m=L.m,X=L.u,Z=L.z,B=L.B;
        I v=one+r,b=(B*v-one)/X,x=-X*w/r;
        I h=r/(X*(one+w+w/r)),H=L.height(r,w);
        H.b=fmin(H.b,B.b);
        if(H.a>H.b)return false;
        I g=(B-H)/X;
        g.a=fmax(0.,g.a);
        c[0]=-x/L.s;c[1]=X*(one+w+w/r)/L.s;
        c[2]=L.P/(m-one);c[3]=-L.Q/(m-one);
        dist[0]=n*h;dist[1]=g;dist[2]=m*L.k;dist[3]=A;
        a[0]=one;b0[0]=I(0.);u[0]=I(0.);v0[0]=one;
        a[1]=H;b0[1]=h;u[1]=x;v0[1]=one;
        a[2]=B;b0[2]=b;u[2]=X;v0[2]=v;
        a[3]=A;b0[3]=b+L.k*(one+b*Z)/B;u[3]=Z;v0[3]=(one+b*Z)/B;
        D=v0[3]-(Z+one)*b0[3]/A;
        om[0]=x/n;et[0]=one/n-one;
        om[1]=X-x/n;et[1]=v-one/n;
        om[2]=Z/m-X;et[2]=v0[3]/m-v;
        om[3]=-one-Z/m;et[3]=D-v0[3]/m;
        I W=(w-L.s)*H;
        image0[0]=L.F.image(B,X,W,w,A);image0[1]=I(0.);image0[2]=L.C.image(B,X,W,w,A);
        power0[0]=L.F.power(B,X,W,w);power0[1]=one;power0[2]=L.C.power(B,X,W,w);
        for(int i=0;i<4;i++)if(!c[i].valid()||!dist[i].valid()||!om[i].valid()||!et[i].valid())return false;
        return A.valid()&&D.valid();
    }
