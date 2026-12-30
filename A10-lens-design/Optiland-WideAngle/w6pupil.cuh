// Canonical pupil remapping Q=[m,0;h,1/m]. Preserve entrance pupil
// position and full d matrix while changing angular shear and aperture.
struct WP {
    WHMap F,G,H;
    double petz,a,g,len,slip;
    DEV void init(const Lens&v){
        F={1.,0.,0.,1.};G=F;H=F;
        petz=0.;a=0.;g=0.;len=0.;
        double n=1.;
        for(int k=0;k<=11;k++)if(k!=5){
            double n1=k%2?1.:dindex(v,k,1),p=(n1-n)*v.a[k],t=v.a[16+k]/n1;
            petz+=p/(n*n1);
            if(k<5){F.put(p,t);a+=v.a[16+k];}
            if(k>=6&&k<=10){G.put(k==6?0.:p,t);g+=v.a[k+16];}
            H.put(p,t);len+=v.a[k+16];n=n1;
        }
    }
    DEV void translate(double e){
        // L' = Q L T(e), R' = R Q^-1. Illumination is collimated.
        // This is a change in the lens target, not a physical extra gap.
        F.b+=e*F.a;F.d+=e*F.c;H.b+=e*H.a;H.d+=e*H.c;
    }
    HDEV bool map(const Lens&o,Lens&v,double m,double&shear,double&de,double&pe,double&lerr){
        // Keep final E6 power, all lengths, central E5 powers free to be
        // chosen BEFORE the solution. Infer shear from N.b, solve outer powers.
        v.a[11]=o.a[11]*(1.-o.n[16])/(1.-v.n[16]);
        double r=v.a[22]/v.n[10],s=v.a[23],b=v.a[24]/v.n[13],t=v.a[25],z=v.a[26]/v.n[16];
        double x=(v.n[13]-1.)*v.a[8],y=(1.-v.n[13])*v.a[9];
        WHMap N={1.,0.,0.,1.};N.put(0.,s);N.put(x,b);N.put(y,t);
        double J=G.b-z*G.d,K=G.a-z*G.c;
        if(!(fabs(J)>1.e-6&&fabs(N.b)>1.e-6&&r>0.))return false;
        double A=(J*m-N.b)/r,d=(A-K/m)/J,D=m*G.d-r*(G.c/m+G.d*d);
        double p=(N.a-A)/N.b,q=(N.d-D)/N.b;
        v.a[7]=p/(1.-v.n[10]);v.a[10]=q/(v.n[16]-1.);
        double newjoint=(v.n[10]-v.n[7])*v.a[6],oldjoint=(o.n[10]-o.n[7])*o.a[6];
        shear=m*newjoint-oldjoint/m-d;
        // The relay in front of the stop is Q F. Strip the known E3
        // entry, E2 exit and glass translations. Recover first 3 powers.
        WHMap W={m*F.a,m*F.b,shear*F.a+F.c/m,shear*F.b+F.d/m};
        W.put(0.,-v.a[20]/v.n[7]);W.put(-(v.n[7]-1.)*v.a[4],-v.a[19]);
        W.put((v.n[4]-1.)*v.a[3],-v.a[18]/v.n[4]);
        double h=v.a[16]/v.n[1],l=v.a[17],B=W.b;slip=B;
        if(!(fabs(B)>.001&&l>.001))return false;
        v.a[0]=(B-l-h*W.a)/(h*B*(v.n[1]-1.));
        v.a[1]=(h+l-B)/(h*l*(1.-v.n[1]));
        v.a[2]=(B-h-l*W.d)/(l*B*(v.n[4]-1.));
        WP after;after.init(v);
        de=fmax(H.err(after.H),fmax(fabs(after.F.a-m*F.a),fabs(after.F.b-m*F.b)));
        pe=after.petz-petz;lerr=after.len-len;
        return isfinite(de+pe+lerr)&&de<1.e-8&&fabs(lerr)<1.e-8;
    }
};
// Approximate normalized short-separation OTF boundary loss using the
// diametral intensities and projected output angular widths at 30 degrees.
HDEV bool pupilTest(const Lens&v,double*res,int&rays,int&steps){
    double cap=1.,edge=1.e3,dist=0.,tmin=1.,power=0.,metric=0.,span=0.,R[16]={};
    for(int f=0;f<3;f++){
        double theta=f==0?0.:f==1?20.:30.,target=ef*tan(theta*PI/180.);
        double sy=0.,s=0.;
        #pragma unroll 1
        for(int w=0;w<3;w++){
            double log[6],yplus=0.,yminus=0.,dx=0.;
            #pragma unroll 1
            for(int u=0;u<6;u++){
                double x=u==1?1.:u>3?.57:0.;
                double y=u==2?1.:u==3?-1.:u==4?.70:u==5?-.70:0.;
                Hit h;double r[16],walk;
                ++rays;
                if(!shoot(v,w,theta,x,y,h,r,walk,steps)||!(walk>=-.26))return false;
                edge=fmin(edge,walk);log[u]=2.*h.logA;
                if(!u&&w==1&&f)dist=fmax(dist,fabs(h.y/target-1.));
                if(u==2)yplus=h.v;
                if(u==3)yminus=h.v;
                if(u==1)dx=2.*fabs(h.u);
                tmin=fmin(tmin,exp(log[u]));
                for(int k=0;k<16;k++)R[k]=fmax(R[k],r[k]);
                sy+=h.y-target;s+=sq(h.y-target)+sq(h.x);
            }
            double dy=fabs(yplus-yminus);
            if(!(dy>.02&&dx>.02))return false;
            double t=.5*(exp(log[2]-log[0])+exp(log[3]-log[0])),u=exp(log[1]-log[0]);
            double norm=(1.+t+u+exp(log[4]-log[0])+exp(log[5]-log[0]))*.2;
            double h=(f==2?.50:.25)/3.;
            metric+=h*(sq(t/(dy*norm))+sq(u/(dx*norm)));
            if(f==2)span+=dy/3.;
        }
        power+=fmax(0.,s-sy*sy/18.)/54.;
    }
    R[4]=R[5]=R[6]=R[7]=fmax(fmax(R[4],R[5]),fmax(R[6],R[7]));
    for(int k=0;k<16;k+=2)R[k]=R[k+1]=sqrt(fmax(R[k],R[k+1]))*1.00001+.00012;
    for(int k=0;k<16;k++)cap=fmin(cap,.999954-fabs(v.a[k])*R[k]);
    for(int k=0;k<15;k++)if(k!=5){
        double rho=fmin(R[k],R[k+1]);
        edge=fmin(edge,v.a[16+k]-sag(v.a[k],rho)+sag(v.a[k+1],rho)-(k%2?.0003:1.00006));
    }
    res[0]=sqrt(power);res[1]=cap;res[2]=edge;res[3]=dist;res[4]=tmin;
    res[5]=R[4];res[6]=v.a[32]/R[4];res[7]=metric;res[8]=span;
    return isfinite(metric+span+power+cap+edge+dist+tmin);
}


HDEV int pupilSolve(WP&f,const Lens&o,Lens&v,double m,double*p,int mode,double ci){
    double a[3];
    double radius=mode==2?10.:.20;
    for(int k=0;k<3;k++){
        WP g=f;
        if(mode==2)g.translate(radius*(k-1));
        double h,r,e,u;v.a[5]=v.a[6]=mode==2?ci:radius*(k-1);
        if(!g.map(o,v,m,h,r,e,u))return 0;
        a[k]=g.slip*e;
    }
    double z=.5*(a[0]+a[2])-a[1],l=.5*(a[2]-a[0]),c=a[1];
    if(fabs(z)<1.e-16){
        if(!(fabs(l)>1.e-16))return 0;p[0]=-radius*c/l;return 1;
    }
    double disc=fma(-4.*z,c,l*l);
    if(!(disc>=0.))return 0;
    double u=-.5*(l+copysign(sqrt(disc),l));p[0]=radius*u/z;
    if(u==0.||disc==0.)return 1;
    p[1]=radius*c/u;return 2;
}
KERNEL void pupilScan(const Lens*src,const Lens*dest,int count,int off,unsigned salt,
       double m0,double m1,int petz,int wide,double reward,int*stats,double*rows,Lens*bank,double*cal){
   int id=off+blockIdx.x*blockDim.x+threadIdx.x;
   if(id>=count)return;
   const Lens&o=*src;
   Lens v=id?*dest:o;
   double*r=rows+2*id*WHD;
   r[0]=r[1]=r[WHD]=r[WHD+1]=1.e60;
   WP f;f.init(o);
   int ns[WHK]={};ns[0]=1;
   unsigned rng=(id+1)*403123u+salt*197119u+117u;
   whrand(rng);whrand(rng);
   double m=1.,ci=o.a[6],ans[2];
   if(id){
      m=m0+(m1-m0)*whrand(rng);
      double a[]={.008,.022,.065,.22,.64,1.2,2.,3.};
      double step=a[(id-1)%8]*(wide?1.:.24);
      // Track can also move from the front relay into E4-E6.
      double shift=step*3.*(1.-2.*whrand(rng));
      double h=whrand(rng);
      v.a[16]=2.00006+.42*step*h*h*h;
      h=whrand(rng);v.a[20]=2.00006+.53*step*h*h;
      v.a[18]=fmax(2.00006,o.a[18]+step*(3.*whrand(rng)-1.));
      v.a[19]=fmax(.00033,o.a[19]+step*(3.5*whrand(rng)-2.5));
      v.a[17]=f.a-v.a[16]-v.a[18]-v.a[19]-v.a[20]-shift;
      if(!(v.a[17]>.01))return;
      v.a[3]=o.a[3]+.033*step*(2.*whrand(rng)-1.);
      v.a[4]=o.a[4]+.026*step*(2.*whrand(rng)-1.);
      h=whrand(rng);
      v.a[23]=.00031+(o.a[23]-.00031)*exp(-2.*step)+.34*step*h*h*h;
      h=whrand(rng);v.a[24]=2.00006+.39*step*h*h;
      v.a[25]=fmax(.00031,o.a[25]+step*(1.7*whrand(rng)-.7));
      v.a[26]=fmax(2.00006,o.a[26]+step*(3.*whrand(rng)-1.65));
      v.a[22]=f.g-v.a[23]-v.a[24]-v.a[25]-v.a[26]+shift;
      if(!(v.a[22]>2.00006))return;
      v.a[8]=(o.n[13]-1.)/(v.n[13]-1.)*o.a[8]+step*(2.*whrand(rng)-1.)*.018;
      v.a[9]=(o.n[13]-1.)/(v.n[13]-1.)*o.a[9]+step*(2.*whrand(rng)-1.)*.027;
      ci*=pow(m,-whrand(rng))*exp(-step*.09*whrand(rng));
   }
   int num=1;
   if(petz)num=pupilSolve(f,o,v,m,ans,petz,ci);
   else ans[0]=ci;
   ns[1]=num>0;ns[2]=num;ns[3]=num>1;
   double best=1.e40;
   #pragma unroll 1
   for(int i=0;i<num;i++){
       double c=petz==2?ci:ans[i],entrance=petz==2?ans[i]:0.;
       if(!(fabs(entrance)<28.))continue;
       if(!(c>0.&&c<.26))continue;
       v.a[5]=v.a[6]=c;
       double shear,e,p,l;
       WP translated=f;translated.translate(entrance);
       if(!translated.map(o,v,m,shear,e,p,l))continue;
       if(petz&&fabs(p)>2.e-9)continue;
       ns[4]++;
       double z[NZ];encode(v,z);chart(v,z);
       double chk=fmax(e,fmax(fabs(l),fabs(v.a[32]-m*o.a[32])));
       if(!id){
           for(int k=0;k<33;k++)chk=fmax(chk,fabs(v.a[k]-o.a[k]));
           best=fmin(best,chk);continue;
       }
       if(!(chk<1.e-8&&fabs(v.a[0])<.082&&fabs(v.a[1])<.09&&fabs(v.a[2])<.156&&
        fabs(v.a[7])<.185&&fabs(v.a[8])<.166&&fabs(v.a[9])<.19&&fabs(v.a[10])<.19))continue;
       ns[5]++;
       if(v.a[16]+sag(v.a[1],11.)-sag(v.a[0],11.)<0.)continue;
       if(v.a[18]+sag(v.a[3],6.)-sag(v.a[2],6.)<0.)continue;
       if(v.a[23]+sag(v.a[8],5.15)-sag(v.a[7],5.15)<-.31)continue;
       ns[6]++;
       double q[9];
       if(!pupilTest(v,q,ns[7],ns[8]))continue;
       ns[9]++;
       if(!(q[1]>-.11&&q[2]>-.72&&q[3]<.086&&q[0]<.42))continue;
       ns[10]++;
       double *line=r+i*WHD;
       line[0]=sq(q[0])+sq(.51*fmin(q[1],0.))+sq(.076*fmin(q[2],0.))+sq(1.5*fmax(q[3]-.019999,0.))+sq(.67*p);
       line[1]=line[0]+reward*q[7];
       for(int a=0;a<9;a++)line[2+a]=q[a];
       line[11]=m;line[12]=shear;line[13]=p;line[14]=c;line[15]=chk;line[16]=v.a[32];line[17]=entrance;
       bank[2*id+i]=v;
   }
   if(!id)*cal=best;
   for(int k=0;k<WHK;k++)if(ns[k])atomicAdd(stats+k,ns[k]);
}

