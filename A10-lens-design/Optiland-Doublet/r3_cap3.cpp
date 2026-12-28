// Cartesian interval trace with free curvature of the third surface.
// Only two front faces can be precomputed. Variables c, u, f. A fourth
// variable, common detector displacement, is eliminated analytically.
struct Last {
    J u,f,c,B,k;
    void init(const double*loc,const double*frame){
        k=variable(I(loc[0],loc[1]),0,frame);
        u=variable(I(loc[2],loc[3]),1,frame);
        f=variable(I(loc[4],loc[5]),2,frame);
        J P=J(motion)-((glass2-I(1.))*height)*k;
        J A=J(height)+(P*inv(glass2))*u;
        c=(P+inv(f))/((I(1.)-glass2)*A);
        B=f*A;
    }
    Out ray(const In &r){
        J X(r.X),Y(r.Y),l(r.l),m(r.m),w(r.w);
        J a,b;
        for(int i=0;i<2;i++){
            I eta=i?r.eta:inv(r.eta);
            J q=i?c:k;
            J L=w-q*(l*X+m*Y),rho=X*X+Y*Y;
            if(L.v.a<=0.)throw Invalid{};
            J inc=root(L*L-q*q*rho),d=q*rho/(L+inc);
            J x=X+l*d,y=Y+m*d,h=w*d;
            J first=J(1.)-q*h;
            J K=root(J(1.)-(eta*eta)*(J(1.)-inc*inc))-eta*inc;
            l=eta*l-K*q*x;m=eta*m-K*q*y;
            w=eta*w+K*first;
            if(w.v.a<=0.||first.v.a<=0.)throw Invalid{};
            J iz=inv(w);
            a=l*iz;b=m*iz;
            J span=(i?B:u)-h;
            X=x+span*a;Y=y+span*b;
        }
        return {X,Y,a,b};
    }
};

