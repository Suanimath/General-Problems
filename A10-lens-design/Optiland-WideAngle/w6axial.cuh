// Positive-height inversion of three lengths in a five element rear group.
// The E3-E4 spherical contact IS the actual stop. The central solution
// propagates pre-stop rays from the E3 side of the cemented interface.
struct WA {
   OAAxis<9> axial;
   double nu[8],hs,pin,Z,P,W[2],forward_rms;
};
HDEV void loadA(const Lens&x,OAAxis<9>&a){
   for(int j=0;j<10;j++)for(int w=0;w<3;w++)
       a.medium[j][w]=(j&1)?1.:x.n[3*(j/2+3)+w];
}
HDEV double slab6(const Lens&v,double hs,double nu,double b,int k){
   double a=v.n[9+k]-v.n[10],p=v.n[6+k]-v.n[7];
   return -hs*hs*v.a[6]*(a-p)+nu*nu*b*a/v.n[10];
}
KERNEL void prepA(const Lens*source,WA*r,double*diag){
    const Lens&l=*source;
    auto&A=r->axial;
    loadA(l,A);
    double y=1.,p=0.,n=1.;
    for(int k=0;k<16;k++)if(k!=5){
       double m=(k&1)?1.:dindex(l,k,1);
       if(k==6){r->hs=y;r->pin=p;}
       if(k==7)A.in=p;
       if(k>=7)A.h[k-7]=y;
       p-=(m-n)*l.a[k]*y;
       if(k>=7&&k<15){
           A.b[k-7]=l.a[16+k]/m;
           r->nu[k-7]=p;
       }
       y+=p*l.a[16+k]/m;n=m;
    }
    A.out=p;
    double b=l.a[22]/l.n[10];
    r->Z=A.shear()+b/(r->hs*A.h[0]);
    r->P=A.row(0)+l.a[6]*(1./l.n[7]-1./l.n[10]);
    for(int j=0;j<2;j++)r->W[j]=A.row(1+j)+slab6(l,r->hs,A.in,b,2*j);
    diag[0]=r->hs;diag[1]=r->pin;diag[2]=r->Z;diag[3]=r->P;
    diag[4]=r->W[0];diag[5]=r->W[1];
}
// Reuse full front-end aiming. Stored coordinates are just BEFORE the
// shared curved stop, with depth in the vertex frame of E3's back side.
HDEV bool finiteA(const Lens&z,const WHSeed&r,double*res,int &nr){
    double R[10]={},score=0.,slack=1.e10,dist=0.,tmin=1.,edge=1.e30;
    #pragma unroll 1
    for(int f=0;f<3;f++){
        double ysum=0.,sum=0.;
        #pragma unroll 1
        for(int a=0;a<18;a++){
           const Hit&v=r.rays[18*f+a];
           int w=a/6;
           double x=v.x,y=v.y,z0=v.s,u=v.u,l=v.v,p=sqrt(1.-u*u-l*l),n=z.n[6+w],logA=v.logA;
           nr++;
           #pragma unroll 1
           for(int k=6;k<16;k++){
              double c=z.a[k],m=(k&1)?1.:dindex(z,k,w);
              if(k!=6){
                 double h=z0-.5*c*(x*x+y*y+z0*z0),B=p-c*(x*u+y*l+z0*p),arg=B*B+2*c*h;
                 if(!(arg>0.))return false;
                 double dt=B>0.?-2*h/(B+sqrt(arg)):(B-sqrt(arg))/c;
                 if(!(dt>=-.4))return false;
                 edge=fmin(edge,dt);
                 x+=u*dt;y+=l*dt;z0+=p*dt;
                 if(k&1)logA-=.5*z.al[3*(k>>1)+w]*dt;
              }
              R[k-6]=fmax(R[k-6],x*x+y*y);
              double nx=-c*x,ny=-c*y,nz=1.-c*z0,ct=nx*u+ny*l+nz*p;
              double ratio=n/m,D=1.-sq(ratio)*(1.-ct*ct);
              if(!(D>0.&&ct>0.&&nz>0.))return false;
              double q=sqrt(D)-ratio*ct;
              u=ratio*u+q*nx;l=ratio*l+q*ny;p=ratio*p+q*nz;
              if(!(p>0.))return false;
              z0-=z.a[k+16];n=m;
           }
           if(!(z0<0.))return false;
           x-=u*z0/p;y-=l*z0/p;
           double target=ef*tan((f==0?0.:f==1?20.:30.)*PI/180.);
           if(f&&a==6)dist=fmax(dist,fabs(y/target-1.));
           y-=target;sum+=x*x+y*y;ysum+=y;tmin=fmin(tmin,exp(2.*logA));
        }
        score+=fmax(0.,sum-ysum*ysum/18.)/54.;
    }
    R[0]=fmax(R[0],r.R4);
    for(int i=0;i<10;i+=2)R[i]=R[i+1]=sqrt(fmax(R[i],R[i+1]))*1.00001+.00012;
    for(int i=0;i<10;i++)slack=fmin(slack,.999954-fabs(z.a[6+i])*R[i]);
    for(int k=6;k<=14;k++){
        double rho=fmin(R[k-6],R[k-5]);
        double thick=z.a[16+k]+sag(z.a[k+1],rho)-sag(z.a[k],rho);
        edge=fmin(edge,thick-(k&1?.0003:1.00006));
    }
    res[0]=sqrt(score);res[1]=slack;res[2]=edge;res[3]=dist;res[4]=tmin;
    return isfinite(score);
}
DEV void tripleA(int rank,int*q){
    for(int i=0;i<6;i++)for(int j=i+1;j<7;j++)for(int k=j+1;k<8;k++){
        if(!rank--){q[0]=i;q[1]=j;q[2]=k;return;}
    }
}
HDEV int genA(int idx,unsigned salt,const Lens&old,Lens&v,const WA&r,
            OAAxis<9>&A,OARoot&root,int*t,double*goal,double&span){
    unsigned rng=((idx>>1)+1)*3045691u+15465611u*(salt+271u);
    if(!rng)rng=5923u;
    whrand(rng);whrand(rng);
    // Match the same semi-random shape in both optical models.
    int i=idx>>1;
    tripleA(i%56,t);
    const double spans[]={.004,.012,.028,.06,.13,.25,.5,1.};
    span=idx<112?0.:spans[(i/56-1)&7];
    loadA(v,A);
    double na=v.n[10],ns=v.n[7],h=r.hs;
    double g=old.a[22]*(1.+span*.5*(2.*whrand(rng)-1.));
    g=fmax(2.00006,g);
    double b=g/na;
    double dp=span*1.75*whrand(rng);
    v.a[22]=g;v.a[31]=old.a[31]+dp;
    A.in=r.pin-(na-ns)*v.a[6]*h;
    A.out=r.axial.out;
    A.h[0]=h+b*A.in;
    A.h[8]=r.axial.h[8]-A.out*dp;
    double Z=r.Z-b/(h*A.h[0])-dp/(r.axial.h[8]*A.h[8]);
    if(!(A.h[8]>0.&&A.h[0]>0.&&Z>0.))return 0;
    goal[0]=r.P-v.a[6]*(1./ns-1./na);
    goal[1]=r.W[0]-slab6(v,h,A.in,b,0);
    goal[2]=r.W[1]-slab6(v,h,A.in,b,2);
    double delta=A.h[8]-A.h[0],B=0.,pad[8];
    for(int k=0;k<8;k++){
       double d=old.a[k+23],lo=whmin(7+k);
       double x=d+span*((k&1)?.06:.22)*whrand(rng);
       x=lo+(x-lo)*exp(1.35*span*(2.*whrand(rng)-1.));
       A.b[k]=x/A.medium[k+1][1];
       pad[k]=r.nu[k]+span*.014*(2.*whrand(rng)-1.);
    }
    // An alternative branch trades the E4 exit power for the E5 front.
    // Adjust the intervening space for sag before solving the remaining
    // translations. No edge or finite-ray claim is made at this point.
    if(idx>=112&&((i/448)&1)){
       double y=A.h[0],m=A.medium[2][1];
       double c7=old.a[7]+.13*whrand(rng);
       pad[0]=A.in-(1.-na)*c7*y;
       double gap=A.b[0],want=pad[1];
       for(int k=0;k<4;k++){
          double c8=(pad[0]-want)/((m-1.)*(y+gap*pad[0]));
          gap=fmax(gap,.0004+sag(c7,5.66)-sag(c8,5.66));
       }
       A.b[0]=gap;
    }
    for(int k=0;k<8;k++){delta-=pad[k]*A.b[k];B+=A.b[k];}
    for(int k=0;k<7;k++){
        A.h[k+1]=A.h[k]+(pad[k]+delta/B)*A.b[k];
        if(!(A.h[k+1]>.04))return 0;
    }
    double lo[3];
    for(int k=0;k<3;k++)lo[k]=(whmin(t[k]+7)-2.e-8)/A.medium[1+t[k]][1];
    return A.invert(t,lo,Z,goal,idx&1,root);
}
KERNEL void sampleA(int offset,int total,unsigned salt,const Lens*source,const Lens*dest,
              const WHSeed*ref,const WA*ax,int*statistics,double*summary,Lens*pool,double*closure){
   int idx=offset+blockIdx.x*blockDim.x+threadIdx.x;
   if(idx>=total)return;
   int mode=idx&1,base=mode*total+(idx&~1),counts[WHK]={};
   int*stats=statistics+mode*WHK;
   counts[0]=1;
   double*record=summary+base*WHD;
   for(int k=0;k<2;k++){record[WHD*k]=1.e40;record[WHD*k+1]=1.e40;}
   Lens v=*dest;
   OAAxis<9>A;OARoot r;
   int t[3];double goal[3],span;
   int n=genA(idx,salt,*source,v,*ax,A,r,t,goal,span);
   if(!n){atomicAdd(stats,1);return;}
   counts[1]=1;counts[2]=n;counts[3]=n==2;
   double best=1.e50,b0[3];
   for(int k=0;k<3;k++)b0[k]=A.b[t[k]];
   #pragma unroll 1
   for(int g=0;g<n;g++){
       for(int k=0;k<3;k++)A.b[t[k]]=b0[k]/r.y(g,k);
       double e=A.row(1)-goal[1],f=A.row(2)-goal[2];
       double mismatch=mode?fmax(fabs(e),fabs(f)):fmax(fabs(e-f),fabs(A.row(0)-goal[0]));
       double p[9],curved=0.,distance=0.;A.power(p);
       for(int k=0;k<9;k++){
          double c=p[k]/(A.medium[k+1][1]-A.medium[k][1]);
          v.a[7+k]=c;curved=fmax(curved,fabs(c));
          distance+=sq(10.*(c-source->a[7+k]));
          if(k<8)v.a[23+k]=A.b[k]*A.medium[k+1][1];
       }
       double ttl=0.;
       for(int k=0;k<16;k++){
            ttl+=v.a[k+16];
            distance+=sq(.1*(v.a[16+k]-source->a[16+k]));
       }
       best=fmin(best,sqrt(distance));
       if(!(curved<.32&&ttl<85.&&isfinite(distance)))continue;
       counts[4]++;
       double err=walkH(v,1,nullptr).err(ref->map[1]);
       if(!(err<1.e-8&&mismatch<2.e-9))continue;
       counts[5]++;
       if(distance<1.e-12)continue;
       double x[NZ];encode(v,x);chart(v,x);
       err=walkH(v,1,nullptr).err(ref->map[1]);
       if(!(err<1.e-8))continue;
       counts[6]++;
       double diag[5];bool trace=finiteA(v,*ref,diag,counts[7]);
       if(!trace)continue;
       counts[8]++;
       if(diag[1]>=0.&&diag[2]>=0.&&diag[3]<=.019998&&ttl<=79.99988)counts[9]++;
       if(diag[1]<-.08||diag[2]<-1.||diag[3]>.10)continue;
       counts[10]++;
       WHMap F=walkH(v,0,nullptr),C=walkH(v,2,nullptr);
       double color=dmap(F,ref->map[0])+dmap(C,ref->map[2]);
       double penalty=sq(1.25*fmin(0.,diag[1]))+sq(.08*fmin(0.,diag[2]))
                     +sq(1.7*fmax(0.,diag[3]-.019998))+sq(.032*fmax(0.,ttl-79.99988));
       double*row=record+WHD*g;
       row[0]=color+penalty;
       row[1]=sq(diag[0])+penalty;
       for(int k=0;k<5;k++)row[2+k]=diag[k];
       row[7]=mismatch;row[8]=err;row[9]=sqrt(distance);row[10]=span;
       row[11]=(idx/2)%56;row[12]=ttl;row[13]=g;row[14]=r.minimum;
       row[15]=color;row[16]=n;row[17]=idx;
       pool[base+g]=v;
   }
   if(idx<112)closure[idx]=best;
   for(int k=0;k<WHK;k++)if(counts[k])atomicAdd(stats+k,counts[k]);
}
KERNEL void verifyA(const double*c,int*bad,double*out){
    if(threadIdx.x)return;
    for(int a=0;a<2;a++){
      double maxerr=0.;int recovered=0;
      for(int k=a;k<112;k+=2){
         if(c[k]<2.e-6){maxerr=fmax(maxerr,c[k]);recovered++;}
      }
      if(recovered<36)atomicAdd(bad,1);
      out[2*a]=recovered;out[2*a+1]=maxerr;
    }
}
