// Invert a front relay at a specified entrance bending of E3. Its stop
// and every d-line entry all the way to that stop are held exactly.
struct Relay {
    double p0,q1,p2,q3,p4,a,n,m,b,g,fixed,P;
    double r[2];WHMap J,M;
    DEV double expression(double q){
        q3=q;
        double D=J.d+q*J.b,B=J.b-fixed*D,A=J.a-fixed*(J.c+q*J.a);
        q1=(b+g-B)/(b*g);
        double u=1.-A-g*q1,v=1.-D-b*q1;
        p0=u/B;p2=v/B;
        return u/a+v/n+B*(q1/a+q/n+p4/m-P);
    }
    HDEV int init(const Lens&o,const Lens&v){
        a=v.n[1];n=v.n[4];m=v.n[7];
        M={1.,0.,0.,1.};P=0.;
        double u=1.;
        #pragma unroll 1
        for(int k=0;k<5;k++){
            double l=k%2?1.:dindex(o,k,1);
            double p=(l-u)*o.a[k];
            M.put(p,o.a[16+k]/l);P+=p/(u*l);
            u=l;
        }
        p4=v.a[4]*(m-1.);fixed=v.a[18]/n;b=v.a[16]/a;g=v.a[17];
        J=M;J.put(0.,-v.a[20]/m);J.put(-p4,-v.a[19]);
        // B(P(x)-P0) has degree at most two in the unknown q3.
        double z=expression(0.),y=expression(1.),w=expression(-1.);
        double x=.5*(y+w)-z,l=.5*(y-w);
        double d=fma(-4.*x,z,l*l);
        if(!(d>=0.))return 0;
        if(fabs(x)<1.e-18){
           if(fabs(l)<1.e-16)return 0;
           r[0]=-z/l;return 1;
        }
        double h=-.5*(l+copysign(sqrt(d),l));r[0]=h/x;
        if(d==0.||h==0.)return 1;
        r[1]=z/h;return 2;
    }
    DEV bool fill(Lens&v,int k,double&err,double&pe){
        expression(r[k]);
        v.a[0]=p0/(a-1.);v.a[1]=-q1/(a-1.);
        v.a[2]=p2/(n-1.);v.a[3]=-q3/(n-1.);
        WHMap R={1.,0.,0.,1.};
        R.put(p0,b);R.put(q1,g);R.put(p2,fixed);R.put(q3,v.a[19]);R.put(p4,v.a[20]/m);
        err=R.err(M);pe=fabs((p0+q1)/a+(p2+q3)/n+p4/m-P);
        return err<1.e-9&&pe<1.e-10&&isfinite(p0+q1+p2+q3);
    }
};
HDEV bool probeF(const Lens&v,double*res,int&nray,int&iters){
    double cap=1.,edge=1.e20,delta=0.,minT=1.,sum=0.,trend=0.,R[16]={};
    for(int f=0;f<3;f++){
       double angle=f==0?0.:f==1?20.:30.,T=ef*tan(angle*PI/180.);
       double sy=0.,m=0.;
       #pragma unroll 1
       for(int w=0;w<3;w++){
           double center=0.;
           #pragma unroll 1
           for(int i=0;i<6;i++){
              double x=i==1?1.:i>3?.57:0.;
              double y=i==2?1.:i==3?-1.:i==4?.70:i==5?-.70:0.;
              Hit hit;double h[16],s; nray++;
              if(!shoot(v,w,angle,x,y,hit,h,s,iters)||s<-.25)return false;
              edge=fmin(edge,s);
              if(i==0){
                 center=2.*hit.logA;
                 if(f&&w==1)delta=fmax(delta,fabs(hit.y/T-1.));
              }else if(i<=3)trend+=(center-2.*hit.logA)/27.;
              minT=fmin(minT,exp(2.*hit.logA));
              double u=hit.y-T;
              sy+=u;m+=u*u+hit.x*hit.x;
              for(int k=0;k<=7;k++)R[k]=fmax(R[k],h[k]);
           }
       }
       sum+=fmax(0.,m-sy*sy/18.)/54.;
    }
    R[4]=R[5]=R[6]=R[7]=fmax(fmax(R[4],R[5]),fmax(R[6],R[7]));
    for(int k=0;k<8;k+=2)R[k]=R[k+1]=sqrt(fmax(R[k],R[k+1]))*1.00001+.00012;
    for(int k=0;k<8;k++)cap=fmin(cap,.999954-fabs(v.a[k])*R[k]);
    for(int k=0;k<7;k++)if(k!=5){
       double rho=fmin(R[k],R[k+1]);
       edge=fmin(edge,v.a[16+k]-sag(v.a[k],rho)+sag(v.a[k+1],rho)-(k%2?.0003:1.00006));
    }
    res[0]=sqrt(sum);res[1]=cap;res[2]=edge;res[3]=delta;res[4]=minT;
    res[5]=trend;res[6]=R[4];res[7]=R[0];res[8]=R[2];
    return isfinite(sum+trend+cap+edge+delta);
}

KERNEL void frontF(const Lens*src,const Lens*dest,int N,int off,int band,unsigned salt,
                    int*stats,double*rec,Lens*bank,double*test){
    int id=off+blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=N)return;
    rec+=2*id*WHD;
    for(int k=0;k<2;k++)rec[k*WHD]=rec[k*WHD+1]=1.e40;
    int cnt[WHK]={};cnt[0]=1;
    Lens v=*dest;
    unsigned u=(id+11)*773701u+44759287u*(salt+5u);
    if(!u)u=71;
    whrand(u);whrand(u);
    if(id){
        const double low[]={-.020,-.050,-.097,.0,-.0035};
        const double high[]={0.,-.020,-.050,.044,-.0004};
        v.a[4]=low[band]+whrand(u)*(high[band]-low[band]);
        double q=whrand(u),t=whrand(u),w=whrand(u),l=whrand(u);
        double len=0.;
        for(int j=16;j<=20;j++)len+=v.a[j];
        v.a[16]=2.00006+q*q*q*.9;
        v.a[18]=2.00006+w*4.6;
        v.a[19]=.00031+6.*l;
        v.a[20]=2.00006+t*t*t*.96;
        if(id%3==0){
            v.a[16]=src->a[16];v.a[20]=src->a[20];
            v.a[18]=src->a[18]+w*1.8-.5;
            v.a[19]=src->a[19]+(l-.5)*2.9;
        }
        if(band==4){
            v.a[16]=src->a[16];v.a[20]=src->a[20];
            v.a[18]=src->a[18]+(w-.5)*.65;v.a[19]=src->a[19]+(l-.5)*.68;
        }
        v.a[17]=len-v.a[16]-v.a[18]-v.a[19]-v.a[20];
    }
    Relay A;
    int num=A.init(*src,v);
    cnt[1]=num>0;cnt[2]=num;cnt[3]=num==2;
    double e=1.e90;
    #pragma unroll 1
    for(int j=0;j<num;j++){
       double er,pe;
       if(!A.fill(v,j,er,pe))continue;
       cnt[4]++;
       if(!id){
          double d=0.;
          for(int k=0;k<5;k++)d=fmax(d,fabs(v.a[k]-src->a[k]));
          e=fmin(e,d);
          continue;
       }
       if(!(fabs(v.a[0])<.083&&fabs(v.a[1])<.083&&fabs(v.a[2])<.159&&fabs(v.a[3])<.159))continue;
       cnt[5]++;
       if(v.a[16]+sag(v.a[1],13.)-sag(v.a[0],13.)<0.)continue;
       if(v.a[18]+sag(v.a[3],6.65)-sag(v.a[2],6.65)<0.)continue;
       cnt[6]++;
       double z[NZ];encode(v,z);chart(v,z);
       double val[9];
       if(!probeF(v,val,cnt[7],cnt[8]))continue;
       cnt[9]++;
       if(val[1]<-.07||val[2]<-.95||val[3]>.085||!(val[0]<.42))continue;
       cnt[10]++;
       double pen=sq(.085*fmin(0.,val[2]))+sq(.85*fmin(0.,val[1]))+sq(2.*fmax(0.,val[3]-.019998));
       double *row=rec+j*WHD;
       row[0]=sq(val[0])+pen;
       row[1]=row[0]-.0008*val[5];  // strength of relative rim absorption
       for(int k=0;k<9;k++)row[2+k]=val[k];
       row[11]=v.a[4];row[12]=v.a[3];row[13]=j;row[14]=pe;row[15]=er;row[16]=num;row[17]=id;
       bank[2*id+j]=v;
    }
    if(id==0)*test=e;
    for(int k=0;k<WHK;k++)if(cnt[k])atomicAdd(stats+k,cnt[k]);
}
