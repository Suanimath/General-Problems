// Inputs to this kernel have already passed the exact rational
// existence test of d5_mono.py, including the strict T > delta bound.
DX double midpoint5(I x){return .5*x.a+.5*x.b;}
DX I hull5(I a,I b){return I(fmin(a.a,b.a),fmax(a.b,b.b));}
DX I abbe5(const double* p){return (I(p[1])-I(1.))/(I(p[0])-I(p[2]));}
struct Matrix5{
    I B,b,u,v,Z,U,A,delta,n,m,q;
    DX void load(const double* P,const double* F,const double* G){
        B=I(P[0]);b=I(P[1]);u=I(P[2]);v=(I(1.)+b*u)/B;
        I V=abbe5(G);q=V/abbe5(F);
        Z=I(P[4])*V;U=I(P[5])*V;A=I(P[7]);delta=B-A;
        n=I(F[1]);m=I(G[1]);
    }
    DX void get(I t,I& h,I& x,I& J,I& T) const{
        I H=B-u*t;
        h=b-v*t;
        x=(H-I(1.))/h;
        J=q*(u*H-h*sq(x)/n)-Z-B*(u+I(1.));
        T=q*(-t*u+x*(t-b)/n)+b*Z-B*U;
    }
    DX bool sign(I t,bool hi) const{
        if(t.a<0.||!(b-v*t).nz()||(b-v*t).a<=0.)return false;
        I h,x,J,T;
        get(t,h,x,J,T);
        I p=J*(T+delta/m)+delta*T;
        return p.valid()&&(hi?p.b<0.:p.a>0.);
    }
    DX bool isolate(I& t)const{
        // Only the checked signs are used as evidence. The midpoint
        // estimates and the number of preliminary steps are arbitrary.
        const double B0=B.a,b0=b.a,u0=u.a,v0=midpoint5(v),n0=n.a,m0=m.a;
        const double z=midpoint5(Z),r=midpoint5(U),q0=midpoint5(q),d=midpoint5(delta);
        double L=0.,H=b0/v0;
        for(int j=0;j<47;j++){
            const double g=.5*(H+L);
            const double a=B0-u0*g,h=b0-v0*g,x=(a-1.)/h;
            const double J=q0*(u0*a-h*x*x/n0)-z-B0*(u0+1.);
            const double T=q0*(-g*u0+x*(g-b0)/n0)+b0*z-B0*r;
            const double v=J*(T+d/m0)+d*T;
            if(v>0.)L=g;else H=g;
        }
        for(double eps=4.e-15;eps<1.e-6;eps*=32.){
            t=I(fmax(L-eps,0.),H+eps);
            if((t.a==0.||sign(I(t.a),false))&&sign(I(t.b),true))return true;
        }
        return false;
    }
};
struct Frame5{
    // Matrices on the d line at the four vertices (before refraction).
    I a[4],b[4],u[4],v[4],om[4],et[4],c[4],dist[4],D,A;
    const double *F,*G;
    DX bool make(const Matrix5& L,I t,const double *F0,const double *G0){
        I h,x,J,T;L.get(t,h,x,J,T);
        I n=L.n,m=L.m;
        if(h.a<=0.||T.a<=0.||(T+J/m).a<=0.)return false;
        I z=J/T,k=sq(T)/(T+J/m);
        A=L.A;F=F0;G=G0;
        if(k.a<=0.||z.b>=0.||z.a<=-1.)return false;
        const I one(1.);
        c[0]=-x/(n-one);c[1]=(L.v-one)/((n-one)*h);
        c[2]=(L.u-z)/((m-one)*L.B);c[3]=-(z+one)/((m-one)*L.A);
        dist[0]=n*h;dist[1]=t;dist[2]=m*k;dist[3]=L.A;
        a[0]=one;b[0]=I(0.);u[0]=I(0.);v[0]=one;
        a[1]=L.B-L.u*t;b[1]=h;u[1]=x;v[1]=one;
        a[2]=L.B;b[2]=L.b;u[2]=L.u;v[2]=L.v;
        a[3]=L.A;b[3]=L.b+k*(one+L.b*z)/L.B;u[3]=z;v[3]=(one+L.b*z)/L.B;
        D=v[3]-(z+one)*b[3]/A;
        om[0]=x/n;et[0]=one/n-one;
        om[1]=L.u-x/n;et[1]=L.v-one/n;
        om[2]=z/m-L.u;et[2]=v[3]/m-L.v;
        om[3]=-one-z/m;et[3]=D-v[3]/m;
        for(int i=0;i<4;i++)if(!c[i].valid()||!dist[i].valid()||!om[i].valid()||!et[i].valid())return false;
        return A.valid()&&D.valid();
    }
    DX bool focus(int k,I& d)const{
        I X(1.),P(0.);
        for(int j=0;j<4;j++){
            I N(j<2?F[k]:G[k]),q=(N-I(1.))*c[j];
            P=P+(j&1?q:-q)*X;
            if(j<3)X=X+dist[j]*P/(j&1?I(1.):N);
        }
        if(!P.nz())return false;
        d=-X/P;
        return d.valid();
    }
    DX int physical(I f)const{
        if((f*dist[0]).b<2.||(f*dist[2]).b<2.)return 2;
        if(c[0].b<0.)return 3;
        // The on-axis vertex tangent stop requires a mechanical radius
        // of at least 6.2499 mm (actual rim sample), on BOTH front faces.
        for(int j=0;j<2;j++)if((sq(c[j])*sq(I(6.2499))).a>=sq(f).b)return 3;
        I n=G[1];
        I phi=(c[2]-c[3]+(n-I(1.))*dist[2]*c[2]*c[3]/n);
        if(phi.valid()&&phi.b<=0.)return 4;
        I x,y;
        if(focus(0,x)&&focus(2,y)){
            I d=(x-y)*f;
            if(d.valid()&&(d.a>.100000001||d.b<-.100000001))return 5;
        }
        return 0;
    }
    DX bool axis(int k,I radius,I f,I& slope,I& image) const{
        // e = (radius/f)^2. X,y are coordinates pulled back to
        // the entrance, with the actual axial amplitude divided out.
        I e=sq(radius/f),X(1.),y(0.),dX(0.),dy(0.);
        for(int j=0;j<4;j++){
            I N(j<2?F[k]:G[k]),n0(j<2?F[1]:G[1]);
            I nd=j&1?n0:I(1.),n=j&1?N:I(1.),m=j&1?I(1.):N;
            I chi=(N-n0)/(n0-I(1.));
            I L0=nd*(a[j]*X+b[j]*y),dL=nd*(a[j]*dX+b[j]*dy),L=L0+e*dL;
            I p=u[j]*(X+e*dX)+v[j]*(y+e*dy);
            I pp=sq(p),rr=sq(p+c[j]*L);
            I iw=sq(n)-e*rr,ow=sq(m)-e*rr,ww=sq(n)-e*pp;
            if(iw.a<=0.||ow.a<=0.||ww.a<=0.)return false;
            I ga=root(iw),gb=root(ow),w=root(ww);
            I den=sq(n)-e*(p+c[j]*L)*p+w*ga;
            if(den.a<=0.)return false;
            I sag=c[j]*sq(L)/den;
            if((I(1.)-e*c[j]*sag).a<=0.)return false;
            I C=nd*(I(1.)+chi)*(I(1.)+(N+I(1.))/(ga+gb))/((n+ga)*(m+gb));
            I z=pp/(n+w),lambda=(chi+e*(z+C*rr))/w;
            I K=chi*L0/n;
            I r=chi*dL/n+((I(1.)+chi/n)*z+C*rr)*L/w+(I(1.)+lambda)*sag*p;
            X=X-et[j]*K;y=y+om[j]*K;
            dX=dX-et[j]*r;dy=dy+om[j]*r;
        }
        I p=-(X+e*dX)+D*(y+e*dy);
        I w2=I(1.)-e*sq(p);
        if(!(w2.a>0.))return false;
        I w=root(w2);
        // image in mm relative to Gaussian plane, slope a derivative
        // vs a fractional physical defocus (sensor/f - A).
        image=(y+e*dy)*radius/w;
        slope=p*radius/w;
        return image.valid()&&slope.valid();
    }
};

