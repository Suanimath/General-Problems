// Centre inference for the exit refraction using only rays before that refraction.
// In fields centred on the y-axis, a perfect point image obeys h Kx=(B-R) Jz.
// Unknown image height is approximated by a common scale times sin(theta).
extern "C" __global__ void centre5(const double*X,const double*G,const int*S,const double*P,
           int N,int B,double*res,int*status){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=B)return;
    const double *z=X+9*id;
    const double *f=G+6*id;
    int s=S[id];double*o=res+16*id;
    status[id]=0;
    if(s==3||s==11)return;
    Path l;if(l.init(z,f,s)<1)return;
    double m=f[4],c=l.C,a=l.A-l.d[2]*c/m;
    if(fabs(c+1./l.F)<1.e-12)return;
    double v=(1.-m)/(c+1./l.F),r0=a*v,r1=c*v/m;
    double T=l.d[2],O=r0+T*(1+r1),R=O-T;
    o[0]=r0;o[1]=r1;o[2]=a;o[3]=c;
    if(fabs(1.+r1)<1.e-9)return;
    double acc[10]={};
    double lo=2.,hi=1.e50,worst=0.;
    for(int fov=1;fov<=2;fov++){
        double si=sin(.02617993877991494365*fov),co=cos(.02617993877991494365*fov);
        for(int k=0;k<3;k++)for(int j=0;j<N;j++){
            double ox,oy,miss;
            if(!l.aim(k,P[3*j]*l.stop,P[3*j+1]*l.stop,si,co,ox,oy,miss))return;
            Ray q{ox,oy,0.,si,co};
            for(int j=0;j<3;j++){
                Cap w;Ray b{};
                if(!hit(q,l.c[j],w)||!refract(q,l.N[k][j]/l.N[k][j+1],w,b))return;
                double len=((j==2?0.:l.d[j])-w.z)/b.n;
                b.x=w.x+len*b.l;b.y=w.y+len*b.m;q=b;
            }
            double g=f[k+3],W=q.n*g,u=q.l*g,t=q.m*g;
            double L=ox*si,H=q.x*W,Y=q.y*W;
            double X0=H+r0*u,Y0=Y+r0*t,X1=(1.+r1)*u,Y1=(1.+r1)*t;
            double A=X1*X1+Y1*Y1-r1*r1,D=X0*X1+Y0*Y1-r0*r1,C=X0*X0+Y0*Y0+L*L-r0*r0;
            if(A>0.){
                double d=D*D-A*C;
                if(d<0.)return;
                double q0=-D-copysign(sqrt(d),D);
                if(q0==0.)return;
                double t0=q0/A,t1=C/q0;
                lo=max(lo,min(t0,t1));hi=min(hi,max(t0,t1));
            }
            double xh=H+O*u,yh=Y+O*t;
            worst=max(worst,(xh*xh+yh*yh+L*L)/(R*R));
            for(int k0=0;k0<2;k0++){
                double a1=si*H,a2=si*u;
                double w=P[3*j+2]/(k0?max(1.e-9,xh*xh+yh*yh):1.);
                double *p=acc+k0*5;
                p[0]+=w*a1*a1;p[1]+=w*a2*a2;p[2]+=w*a1*a2;p[3]+=w*L*a1;p[4]+=w*L*a2;
            }
        }
    }
    for(int k=0;k<2;k++){
        double *p=acc+k*5;
        double den=p[1]*p[3]-p[2]*p[4],num=p[0]*p[4]-p[2]*p[3];
        o[4+k]=(fabs(den)<1.e-25?T:(num/den-r0)/(1.+r1));
    }
    o[6]=lo;o[7]=hi;o[8]=worst;
    // Finite-wavelength first column before the exit surface.
    for(int j=0;j<2;j++){
        int k=j*2;double p=0.,b=1.;
        for(int ii=0;ii<3;ii++){
            double n=l.N[k][ii+1];
            p-=l.c[ii]*(n-l.N[k][ii])*b;
            if(ii<2)b+=l.d[ii]*p/n;
        }
        o[9+j*2]=b;o[10+j*2]=p;
    }
    double F=o[9],C=o[11],P1=o[10],P2=o[12];
    double alt=fabs(P1-P2)>1.e-12?(f[5]*C-f[3]*F)/(P1-P2):O;
    o[13]=(alt-r0)/(1.+r1);
    o[14]=fabs(P1/f[3]-P2/f[5])>1.e-14?(C-F)/(P1/f[3]-P2/f[5]):T;
    double U=(f[3]-1.)*F-(f[5]-1.)*C+(P1-P2)*r0;
    double V=(f[3]-1.)*P1/f[3]-(f[5]-1.)*P2/f[5]+(P1-P2)*r1;
    o[15]=fabs(V)>1.e-14?-U/V:T;
    status[id]=1;
}
