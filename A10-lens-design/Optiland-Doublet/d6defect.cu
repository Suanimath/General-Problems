
// Active first-surface/tangent stop remains fixed within a correction.
// Same d-line EFL by solving the fourth curvature. The axial offset,
// not the sensor-to-last-vertex distance, is the independent defocus.
DHD bool drBuild(const double*S,const double*g,const double*dx,double mult,double*t){
    const double f=S[9],n=g[1],m=g[4];
    for(int i=0;i<3;i++){t[i]=fma(.01*mult,dx[i],S[i]);t[i+4]=fma(10.*mult,dx[i+3],S[i+4]);}
    if(!(t[4]>=2.&&t[6]>=2.&&t[5]>1.e-6))return false;
    Matrix6 A=train6(S,n,m),B={1.,0.,0.,1.};
    B.glass((n-1.)*t[0],t[4]/n,(1.-n)*t[1]);B.space(t[5]);
    B.glass((m-1.)*t[2],t[6]/m,0.);
    t[3]=(B.c+1./f)/((1.-m)*B.a);
    t[7]=S[7]+f*(B.a-A.a);t[8]=6.25;t[9]=f;
    return t[7]>0.&&isfinite(t[3]+t[7]);
}
DHD bool drModel(const double*s,const double*g,int mode,int&nr,double*dx){
    constexpr double h=5.e-6;
    double P[7][10],D[7]={},H[8][8]={};
    for(int j=0;j<10;j++)P[0][j]=s[j];
    #pragma unroll 1
    for(int t=0;t<6;t++){
        D[t]=1.;
        if(!drBuild(s,g,D,h,P[t+1]))return false;
        D[t]=0.;
    }
    #pragma unroll 1
    for(int j=0;j<3;j++){
        double ang=j*.026179938779914943,pc=s[9]*tan(ang),cent[8]={};
        const double Y[]={.923879532511286756,.382683432365089772,-.382683432365089772,-.923879532511286756};
        const double X[]={.382683432365089772,.923879532511286756,.923879532511286756,.382683432365089772};
        #pragma unroll 1
        for(int w=0;w<3;w++)for(int k=0;k<8;k++){
            double l=6.25*sqrt((k&1)?.7886751345948129:.2113248654051871);
            double x=l*X[k/2],y=l*Y[k/2];
            double a[8],b[8],R[4]={},step=1.e90,cl=1.;
            #pragma unroll 1
            for(int t=0;t<=6;t++){
                double u[2],z[2];
                nr++;
                if(!fixed6(P[t],g,mode,w,ang,x,y,u,z,R,step,cl))return false;
                if(!t){a[0]=z[0];b[0]=z[1]-pc;a[7]=u[0];b[7]=u[1];}
                else{a[t]=(z[0]-a[0])/h;b[t]=(z[1]-pc-b[0])/h;}
            }
            for(int i=0;i<8;i++){
                cent[i]+=b[i];
                for(int k=0;k<=i;k++)H[i][k]=fma(a[i],a[k],fma(b[i],b[k],H[i][k]));
            }
        }
        for(int i=0;i<8;i++)for(int k=0;k<=i;k++)H[i][k]-=cent[i]*cent[k]/24.;
    }
    // Common image offset by Schur complement, then six damped geometry moves.
    if(!(H[7][7]>1.e-16&&H[0][0]>0.))return false;
    for(int i=1;i<7;i++)for(int k=0;k<=i;k++)
        H[i][k]-=H[7][k]*(H[7][i]/H[7][7]);
    for(int i=1;i<7;i++)H[i][i]+=2.e-6*H[i][i]+2.e-8;
    for(int i=1;i<7;i++){
        for(int k=1;k<=i;k++){
            double u=H[i][k];
            for(int t=1;t<k;t++)u-=H[i][t]*H[k][t];
            if(i==k&&!(u>1.e-18))return false;
            H[i][k]=i==k?sqrt(u):u/H[k][k];
        }
        double u=-H[i][0];
        for(int t=1;t<i;t++)u-=H[i][t]*dx[t-1];
        dx[i-1]=u/H[i][i];
    }
    double lim=1.;
    for(int i=6;i>0;i--){
        double u=dx[i-1];
        for(int t=i+1;t<=6;t++)u-=H[t][i]*dx[t-1];
        dx[i-1]=u/H[i][i];
        if(!isfinite(dx[i-1]))return false;
        lim=fmin(lim,1.2/fmax(1.e-24,fabs(dx[i-1])));
        if(i>3&&dx[i-1]<0.)lim=fmin(lim,.095*(s[i]-(i==5?1.e-6:2.))/(-dx[i-1]));
    }
    for(int i=0;i<6;i++)dx[i]*=lim;
    return lim>0.;
}
DHD double drRaw(double*s,const double*g,int mode,int&nr,double&fc){
    auto F=train6(s,g[0],g[3]),C=train6(s,g[2],g[5]);
    fc=-F.a/F.c+C.a/C.c;
    if(!isfinite(fc))return 1.e80;
    return drDense(s,g,mode,nr)+.04*sq6(fmax(0.,fabs(fc)-.099999));
}
DHD bool meritDH(double*S,const double*G,const DHRef&r,double&after,double&before,
                 double&fc,int&nr,int&slot){
    slot=S[0]<0.?0:10;
    before=drRaw(S,G,slot,nr,fc);
    if(!(before<1.e30&&isfinite(before)))return false;
    after=before;
    if(before>DR_MERIT_CEILING)return true;
    double x[10];for(int k=0;k<10;k++)x[k]=S[k];
    #pragma unroll 1
    for(int j=0;j<DR_STEPS;j++){
        double d[6],u[10],best[10],mer=after;
        if(!drModel(x,G,slot,nr,d))break;
        #pragma unroll 1
        for(int i=0;i<3;i++){
          if(!drBuild(x,G,d,1./double(1<<i),u))continue;
          double cf;
          double v=drRaw(u,G,slot,nr,cf);
          if(v<mer){mer=v;for(int l=0;l<10;l++)best[l]=u[l];}
        }
        if(!(mer<after))break;
        after=mer;for(int l=0;l<10;l++)x[l]=best[l];
    }
    // Do not hand the corrected design to the second ranker. Both arms
    // start their long solve at the same reconstructed, refocused root.
    return true;
}

