    int mode=epoch%18;
    int col=(mode+1)%3;
    double F0=100.999993;
    double sig=neg?1.:-1.;
    double factor=q/fabs(1.-q);
    double x,y,z,t,h,eps,delta;
    double tau=mode<3?.06:(mode<6?.24:(mode<9?.55:1.));
    double V=(n-1.)/(f[0]-f[2]),W=(m-1.)/(s[0]-s[2]);
    if(mode<9){
        double nf=n-1.,mf=m-1.;
        double xi=neg?-.335:-.56,yi=neg?1.907:-2.29;
        x=xi*exp(.65*tau*rng.normal());
        t=(neg?1.327:.26)*exp(.7*tau*rng.normal());
        double b=neg?1.64:2.;
        y=yi*exp(.45*tau*rng.normal())*pow(min(2.,max(.61,factor/b)),mode<3?.28:.62);
        // Set the slope of F at zero relative to the finite entrance pupil:
        // 1/a+1/m-1 = -(m-1)z/[m(m+z)].
        double D=tau*.043*rng.normal()+(mode<3?.0138:(mode<6?0.:.021));
        z=-m*m*D/(m-1.+m*D);
        h=5.1*exp(.128*tau*rng.normal());
        eps=(col==0?4.52e-5:(col==1?2.97e-5:-5.35e-5))+tau*.0011*rng.normal();
        delta=(col==0?.001375:(col==1?.001387:.00123))+tau*.0025*rng.normal();
    }else if(mode<15){
        x=mode<12?-.02-2.*rng.unit():.04+1.96*rng.unit();
        y=sig*.31*exp(2.6*rng.unit());
        z=mode<12?-2.+3.1*rng.unit():.25*rng.normal();
        t=.024*exp(4.61*rng.unit());
        h=2.6+3.6*rng.unit();eps=.005*rng.normal();delta=.008*rng.normal();
    }else{
        x=-.32*exp(.27*rng.normal());t=1.32*exp(.30*rng.normal());
        double D=(rng.unit()-.5)*.012;
        z=-m*m*D/(m-1.+m*D);
        h=5.1+1.1*rng.sym();
        double a=1.+x*t/n;
        double temp=neg?(q+(1.-a)*x/n)/max(.01,(1.-q)*a):(-factor);
        y=sig*min(4.,max(.4,fabs(temp)))*exp(.17*rng.normal());
        eps=.0009*rng.normal();delta=.0015+.0022*rng.normal();
    }
    double Z=h,S=eps,R=delta,C=(double)col,roots[8];
    int nr=two5(n,m,f[col],s[col],x,y,z,t,h/F0,eps,delta,roots)?1:0;
