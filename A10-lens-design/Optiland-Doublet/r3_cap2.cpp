// Prepend the interval derivative operations of r2_enclose.cpp with D=2.
// Do not use the angular chart here. Use physical vertex separation, 1/f,
// Cartesian Snell and a least-squares detector common to all fields.
struct In {
    I X,Y,l,m,w,eta;
    void init(const double*spec,const double*glass,const double*node,I sa,I ca,int wave){
        I n[4]={I(1.),I(glass[wave]),I(1.),I(glass[3+wave])};
        eta=n[3];X=I(6.25)*I(node[0]);Y=I(6.25)*I(node[1]);l=I(0.);m=sa;w=ca;
        for(int j=0;j<3;j++){
            I e=n[j]/n[j+1],c(spec[2*j],spec[2*j+1]);
            I B=w-c*(X*l+Y*m),rho=X*X+Y*Y;
            if(B.a<=0.)throw Invalid{};
            I inc=root(B*B-c*c*rho),L=c*rho/(B+inc);
            I x=X+l*L,y=Y+m*L,h=w*L;
            I K=root(I(1.)-e*e*(I(1.)-inc*inc))-e*inc;
            l=e*l-K*c*x;m=e*m-K*c*y;
            w=e*w+K*(I(1.)-c*h);
            if(w.a<=0.)throw Invalid{};
            I d=j==2?I(0.):I(spec[6+2*j],spec[7+2*j]);
            I t=(d-h)/w;
            X=x+l*t;Y=y+m*t;
        }
    }
};
struct Out {J x,y,a,b;};
static vector<In> table2;
static I height,motion,glass2;
struct Last {
    J u,f,c,B;
    void init(const double*loc,const double*frame){
        u=variable(I(loc[0],loc[1]),0,frame);
        f=variable(I(loc[2],loc[3]),1,frame);
        J A=J(height)+(motion/glass2)*u;
        c=(J(motion)+inv(f))/((I(1.)-glass2)*A);
        B=f*A;
    }
    Out ray(const In &r){
        J X=J(r.X)+(r.l/r.w)*u,Y=J(r.Y)+(r.m/r.w)*u;
        J L=J(r.w)-c*(r.l*X+r.m*Y),rho=X*X+Y*Y;
        if(L.v.a<=0.)throw Invalid{};
        J inc=root(L*L-c*c*rho),d=c*rho/(L+inc);
        J x=X+r.l*d,y=Y+r.m*d,h=r.w*d;
        J first=J(1.)-c*h;
        J K=root(J(1.)-(r.eta*r.eta)*(J(1.)-inc*inc))-r.eta*inc;
        J l=J(r.eta*r.l)-K*c*x,m=J(r.eta*r.m)-K*c*y;
        J w=J(r.eta*r.w)+K*first;
        if(w.v.a<=0.||first.v.a<=0.)throw Invalid{};
        J a=l/w,b=m/w;
        return {x+(B-h)*a,y+(B-h)*b,a,b};
    }
};
}
extern "C" int begin2(const double*spec,const double*n,const double*directions,const double*nodes,int N){
    try{
        height=I(1.);motion=I(0.);glass2=I(n[4]);
        I med[4]={I(1.),I(n[1]),I(1.),glass2};
        for(int j=0;j<3;j++){
            motion=motion-(med[j+1]-med[j])*height*I(spec[2*j],spec[2*j+1]);
            if(j<2)height=height+motion*I(spec[6+2*j],spec[7+2*j])/med[j+1];
        }
        table2.resize(N*9);
        for(int a=0;a<3;a++){
            const double*r=directions+4*a;
            for(int j=0;j<3*N;j++)table2[a*3*N+j].init(spec,n,nodes+3*(j%N),I(r[0],r[1]),I(r[2],r[3]),j/N);
        }
        return table2.size();
    }catch(Invalid&){return 0;}
}
extern "C" int profile2(const double*loc,const double*frame,const double*extent,
                             const double*nodes,int N,double*result){
    try{
        for(int j=0;j<D;j++)widths[j]=extent[j];
        Last optic;
        optic.init(loc,frame);
        vector<Out> buf(N*3);
        J a,b,c;
        for(int k=0;k<3;k++){
            J cx,cy,ca,cb;
            for(int j=0;j<3*N;j++){
                Out&r=buf[j];
                r=optic.ray(table2[k*3*N+j]);
                I w(nodes[3*(j%N)+2]);
                cx=cx+w*r.x;cy=cy+w*r.y;ca=ca+w*r.a;cb=cb+w*r.b;
            }
            I iw=inv(I(3.));
            cx=iw*cx;cy=iw*cy;ca=iw*ca;cb=iw*cb;
            for(int j=0;j<3*N;j++){
                Out&r=buf[j];
                I w(nodes[3*(j%N)+2]);
                J x=r.x-cx,y=r.y-cy,l=r.a-ca,m=r.b-cb;
                a=a+w*(x*x+y*y);b=b+w*(x*l+y*m);c=c+w*(l*l+m*m);
            }
        }
        if(c.v.a<=0.)throw Invalid{};
        J score=(I(2500.)/I(9.))*(a-b*b/c);
        int pos=0;
        auto put=[&](I v){result[pos++]=v.a;result[pos++]=v.b;};
        put(score.c);put(score.v);put((optic.B-b/c).v);
        for(int i=0;i<D;i++)put(score.g0[i]);
        for(int i=0;i<D;i++)put(score.g[i]);
        for(int i=0;i<D;i++)for(int j=0;j<D;j++)put(score.h[index(i,j)]);
        put(b.c);put(c.c);put((-1.*b/c).v);put(c.v);
        return pos;
    }catch(Invalid&){return 0;}
}

