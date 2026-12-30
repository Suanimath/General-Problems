// Optical response to scaling n-1 is an exact energy in axial height
// increments over physical, not reduced, lengths. Use this identity to
// recover both inner heights and the gap, releasing the d-line shear.
struct DHGeometry{
   struct ECond{double conditioning;}r;
   double low,total,t1,tail,unit,A,C,delta,Y1,sign0,lambda,H[2],V[2],GAP[2];
   int mode;
   DHD int solve(const DHRef&b,const double*o,const double*base,const double*g,int family){
       mode=family;
       A=b.M.a;C=b.M.c;
       total=o[4]+o[5]+o[6];t1=o[4];tail=total-t1;
       const double a0=b.height[1]-1.,a1=b.height[2]-b.height[1],a2=A-b.height[2];
       const double e0=a0*a0/t1+a1*a1/o[5]+a2*a2/o[6];
       double dmin=(A-1.)*(A-1.)/total;
       double width0=sqrt(fmax(0.,(e0-dmin)*t1*tail/total));
       double center=1.+(A-1.)*t1/total;
       lambda=(b.height[1]-center)/width0;
       double n=g[1],m=g[4];
       double u=(g[0]-n)/(n-1.),v=(g[2]-n)/(n-1.);
       double p=(g[3]-m)/(m-1.),q=(g[5]-m)/(m-1.);
       double L=b.goal[1],B=b.goal[2];
       r.conditioning=0.;
       if(!(width0>0.&&fabs(lambda)<1.))return 0;
       if(mode){
           // (u-p)Y1-p*delta=L, (v-q)Y1-q*delta=B.
           double det=p*v-u*q;
           r.conditioning=fabs(det)/(fabs(p*v)+fabs(u*q)+1.e-50);
           if(!(r.conditioning>1.e-11))return 0;
           Y1=(p*B-q*L)/det;
           delta=((u-p)*B-(v-q)*L)/det;
       }else{
           delta=e0-A*C;
           r.conditioning=fabs(u-v-p+q)/(fabs(u-v)+fabs(p-q)+1.e-50);
           if(!(r.conditioning>1.e-11))return 0;
           Y1=(L-B+(p-q)*delta)/(u-v-p+q);
       }
       double E=delta+A*C;
       low=E-dmin;
       if(!(low>0.))return 0;
       double width=sqrt(low*t1*tail/total);
       int count=0;
       for(int j=0;j<2;j++){
          double y=center+(j?-1.:1.)*width*lambda;
          if(!(y>.02))continue;
          double nu=(Y1+(y-1.)*(y-1.)/t1)/y;
          double cross=tail*nu-(A-y);
          double rho=tail*low*(1.-lambda)*(1.+lambda);
          double gap=tail*rho/(rho+cross*cross);
          if(!(gap>=1.e-6&&tail-gap>=2.&&y+nu*gap>.02))continue;
          H[count]=y;V[count]=nu;GAP[count]=gap;count++;
       }
       return count;
   }
   DHD bool recover(int j,const DHRef&b,const double*g,double*S,double&df,double&dp){
       double n=g[1],m=g[4];
       double h=H[j],v=V[j],gap=GAP[j],k=h+v*gap,t2=tail-gap;
       double x=(h-1.)*n/t1,z=(A-k)*m/t2;
       S[0]=-x/(n-1.);S[1]=(x-v)/h/(1.-n);
       S[2]=(v-z)/k/(m-1.);S[3]=(z-C)/A/(1.-m);
       S[4]=t1;S[5]=gap;S[6]=t2;S[7]=b.axis;S[8]=6.25;S[9]=b.f;
       Matrix6 M=train6(S,n,m);
       df=fmax(fabs(M.a-A),fmax(100.*fabs(M.c-C),.01*fabs(t1+gap+t2-total)));
       OAAxis<4> Z;
       fillglassDH(Z,g);Z.h[0]=1.;Z.h[1]=h;Z.h[2]=k;Z.h[3]=A;
       Z.in=0.;Z.out=C;Z.b[0]=t1/n;Z.b[1]=gap;Z.b[2]=t2/m;
       double u=Z.row(1)-b.goal[1],w=Z.row(2)-b.goal[2];
       double check=(h-1.)*(h-1.)/t1+gap*v*v+(A-k)*(A-k)/t2-A*C-delta;
       dp=fmax(fabs(check),mode?fmax(fabs(u),fabs(w)):fabs(u-w));
       return df<1.e-8&&dp<1.e-10&&isfinite(df+dp+S[0]+S[1]+S[2]+S[3]);
   }
};
