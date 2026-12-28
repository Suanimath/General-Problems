// A reset around an air-spaced common centre curvature. The original
// separation is retained, so the two facing surfaces have equal sag.
extern "C" __global__ void aperture(double*z,const double*g,const double*history,
    int n,double*record){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    z+=9*i;g+=6*i;record+=4*i;
    record[0]=history[53*i+9];
    record[1]=record[2]=record[3]=0.;
    if(record[0]!=1.e21)return;
    double F=z[8]+100.,a=g[1],b=g[4];
    double V1=(a-1.)/(g[0]-g[2]),V2=(b-1.)/(g[3]-g[5]);
    if(!(F>60.&&a>1.&&b>1.&&V1>0.&&V2>V1&&z[4]>=0.&&z[3]>=.2&&z[5]>=.2))return;
    // Reduced first thickness at most one effective focal length.
    // Leave equal multiplicative factors from unit height to 60/F.
    double t=fmin(10.*z[3],a*F),L=sqrt(60./F);
    double c=fmin(.01*z[0],a*(1.-L)/(t*(a-1.)));
    double A=1.-c*t*(a-1.)/a;
    double u=fmin(10.*z[5],b*(A*F-60.));
    // Achromatic thin-lens split, imposed on the negative thick component.
    double target=V1/((V1-V2)*F);
    double d=(c-target/(a-1.))/A;
    // Impose the same sufficient bound for transmission as aperture().
    double high=fmax(g[0],fmax(g[1],g[2])),low=fmin(g[0],fmin(g[1],g[2]));
    double sine=.052336,Q=6.25/(1.-.052408),h=Q*fabs(c);
    if(!(h<1.&&low>1.&&u>=2.))return;
    double root=sqrt(1.-h*h),j=sqrt(1.-sine*sine)*root-sine*h;
    if(!(j>0.))return;
    double U=sine+h*(sqrt(high*high-1.+j*j)-j);
    if(!(U<.999999))return;
    double p=Q+(t+Q*h/(1.+root))*U/sqrt(low*low-U*U);
    double limit=(.999999-U)/(high*p);
    double r=copysign(fmin(fabs(d),limit),d);
    if(!(r*A>c&&isfinite(r)))return;
    z[0]=100.*c;z[1]=z[2]=100.*r;z[3]=.1*t;z[5]=.1*u;z[6]=0.;
    record[1]=1.;record[2]=z[1];record[3]=z[2];
}
