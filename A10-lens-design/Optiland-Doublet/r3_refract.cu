// Restore transmission at face two by bounding the ray's impact parameter.
// The three indices on each side are F,d,C. No catalogue indices are read.
extern "C" __global__ void aperture(double*z,const double*g,const double*history,
    int n,double*record){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    z+=9*i;g+=6*i;record+=4*i;
    record[0]=history[53*i+9];
    record[1]=record[2]=record[3]=0.;
    if(record[0]!=1.e21)return;
    double t=10.*z[3],gap=10.*z[4],c=.01*z[0],d=.01*z[1],e=.01*z[2];
    double m=fmax(g[0],fmax(g[1],g[2])),l=fmin(g[0],fmin(g[1],g[2]));
    double sine=.052336,Q=6.25/(1.-.052408),h=Q*fabs(c);
    if(!(h<1.&&l>1.&&g[4]>1.&&t>0.&&gap>=0.))return;
    double a=sqrt(1.-h*h);
    double j=sqrt(1.-sine*sine)*a-sine*h;
    if(!(j>0.))return;
    double U=sine+h*(sqrt(m*m-1.+j*j)-j);
    if(!(U<.999999))return;
    double p=Q+(t+Q*h/(1.+a))*U/sqrt(l*l-U*U);
    double limit=(.999999-U)/(m*p);
    if(!(limit>0.&&fabs(d)>limit))return;
    double r=copysign(limit,d);
    // Keep the d-line ratio of paraxial momentum to height after face 3.
    double P=-(g[1]-1.)*c,A=1.+t*P/g[1];
    double v=P+A*(g[1]-1.)*d,w=P+A*(g[1]-1.)*r;
    double x=A+gap*v,y=A+gap*w;
    if(!(x>0.&&y>0.))return;
    double f=e+(w/y-v/x)/(g[4]-1.);
    if(!isfinite(f))return;
    z[1]=100.*r;z[2]=100.*f;
    record[1]=1.;record[2]=z[1];record[3]=z[2];
}
