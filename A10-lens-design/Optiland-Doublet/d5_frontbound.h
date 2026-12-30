// Directed enclosure for the whole positive-height front element.
// Domain coordinates r=v-1, w=-x*r/u, f in mm. u,z,B,k are frozen.
// Symbolic, rational and catalogue checks in d5_focuslaw.py and
// d5_frontgrid.py are necessary preconditions for application.
DX I int5(I a,I b){return I(fmax(a.a,b.a),fmin(a.b,b.b));}
DX I hull5(I a,I b){return I(fmin(a.a,b.a),fmax(a.b,b.b));}
DX double midpoint5(I a){return .5*a.a+.5*a.b;}
DX void put5(double*y,I u){y[0]=u.a;y[1]=u.b;}
struct ColorEdge5{
    I d,q,phi,D,L,K;
    DX void init(I n,I m,I N,I M,I P,I R,I k){
        const I one(1.);
        q=(N-one)/(n-one);d=(N-n)/((n-one)*N);
        const I b=(M-one)/(m-one),Q3=b*P,Q4=b*R;
        K=k*m/M;
        phi=Q3+Q4-K*Q3*Q4;D=one-K*Q4;L=one-K*Q3;
    }
    DX I focus(I B,I u,I W,I w)const{
        I xi=(B+d*(W-I(1.)/q)/(I(1.)-d*w))/u;
        return (L*xi+K)/(phi*xi-D);
    }
    DX I image(I B,I u,I W,I w,I A)const{
        I c=I(1.)-d*w,Y=L-A*phi;
        return q*(c*(Y*B+u*(K+A*D))+Y*d*(W-I(1.)/q));
    }
    DX I power(I B,I u,I W,I w)const{
        I c=I(1.)-d*w;
        return q*(c*(phi*B-u*D)+phi*d*(W-I(1.)/q));
    }
};
struct FrontBand5{
    I u,z,B,k,A,P,Q,n,m,s,gam;
    ColorEdge5 F,C;
    DX void init(const double*T,const double*a,const double*b){
        const I one(1.);
        u=T[0];z=T[1];B=T[2];k=T[3];A=B+z*k;
        n=a[1];m=b[1];s=n-one;P=(u-z)/B;Q=(one+z)/A;
        F.init(n,m,a[0],b[0],P,Q,k);
        C.init(n,m,a[2],b[2],P,Q,k);
        gam=I(6.24989)*u/s;
    }
    DX I disp(I r,I w)const{
        I W=(w-s)*(r+w)/(r+w+r*w);
        return F.focus(B,u,W,w)-C.focus(B,u,W,w);
    }
    DX I covers(I r,double w)const{
        return hull5(disp(I(r.a),I(w)),disp(I(r.b),I(w)));
    }
    DX I height(I r,I w)const{
        return I(1.)/(I(1.)+I(1.)/(inverse(r)+inverse(w)));
    }
    DX int crop(I& r,I& w,I& f,int steps)const{
        const I one(1.),D=one-B;
        // gamma includes a slightly relaxed mechanical radius.
        I kap=gam/I(f.b);
        I low=D/(B-kap),hi=s*I(18.11001)/n;
        r=int5(r,I(low.a,hi.b));
        if(r.a>r.b)return 1;
        I rh(r.b);
        I a=D*rh/(B*rh-D),b=(one/kap-one)*rh/(one+rh);
        w=int5(w,I(a.a,b.b));
        if(w.a>w.b)return 1;
        if(!(w.a>0.&&w.b<9.&&r.a>.01&&r.b<12.))return 98;
        I upper=I(.100000002)/I(f.a);
        I top=covers(r,w.a),bot=covers(r,w.b);
        if(top.b< -upper.b||bot.a>upper.b)return 2;
        // At fixed r, Delta is strictly decreasing in w.
        double lowedge=w.a,highedge=w.b;
        if(top.a>upper.b){
            double a1=w.a,b1=w.b;
            for(int j=0;j<steps;j++){
                double p=.5*(a1+b1);
                if(covers(r,p).a>upper.b)a1=p;else b1=p;
            }
            lowedge=a1;
        }
        if(bot.b< -upper.b){
            double a1=w.a,b1=w.b;
            for(int j=0;j<steps;j++){
                double p=.5*(a1+b1);
                if(covers(r,p).b< -upper.b)b1=p;else a1=p;
            }
            highedge=b1;
        }
        w=I(lowedge,highedge);
        if(w.a>w.b)return 2;
        I wh(w.b),wl(w.a);
        if((B*wh-D).a>0.)r.a=fmax(r.a,(D*wh/(B*wh-D)).a);
        if((one-kap*(one+wl)).a>0.)r.a=fmax(r.a,(kap*wl/(one-kap*(one+wl))).a);
        if(r.a>r.b)return 3;
        f.a=fmax(f.a,(gam*(one+wl+wl/r)).a);
        if(f.a>f.b)return 3;
        return 0;
    }
};

