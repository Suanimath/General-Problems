// Fix every length FIRST. Remove both known end translations and the
// change of power at the E3/E4 shared stop. The remaining d transfer and
// the Petzval sum intersect in two bilinear equations in q8,p9.
// At constant d transfer the second arm adjusts the residual freedom on
// this rational curve to match the true F-C axial image-height difference.
struct Bilin {
    double a,m,n,s,b,t,A,B,D,P,e0,e1,e2,e3,sol[2],step,target;
    int band,mode;
    HDEV int init(const Lens&o,Lens&v,const WHSeed&ref,int i,unsigned salt){
        double a0=o.n[10],m0=o.n[13],n0=o.n[16],h=o.n[7];
        a=v.n[10];m=v.n[13];n=v.n[16];
        double p70=(1.-a0)*o.a[7],q80=(m0-1.)*o.a[8];
        double p90=(1.-m0)*o.a[9],q100=(n0-1.)*o.a[10],p11=(1.-n0)*o.a[11];
        WHMap H={1.,0.,0.,1.};
        H.put((a0-a)*o.a[6],o.a[22]/a0);H.put(p70,o.a[23]);
        H.put(q80,o.a[24]/m0);H.put(p90,o.a[25]);H.put(q100,o.a[26]/n0);
        target=o.a[22]+o.a[23]+o.a[24]+o.a[25]+o.a[26];
        band=(i>>1)&7;mode=i&1;step=0.;
        if(i>=112){
           unsigned r=7764691u*(1u+(i>>1))+97146683u*(5827u+salt);
           if(!r)r=7951u;
           whrand(r);whrand(r);
           double amp[]={.0045,.016,.05,.13,.27,.49,.94,1.6};
           double d=amp[band],l=whrand(r),u=whrand(r),j=whrand(r),x=whrand(r),w=whrand(r);
           if(l<.27){
               double y0=.00032+3.0*u*u*u;
               double y1=2.00008+2.6*j*j*j;
               double y2=.00032+2.4*x*x;
               double y3=2.00008+5.1*w;
               v.a[23]=y0;v.a[24]=y1;v.a[25]=y2;v.a[26]=y3;
           }else{
               v.a[23]=fmax(.00031,o.a[23]+d*(l<.57?.016:.92)*(2.*u-.43));
               v.a[24]=fmax(2.00006,o.a[24]+d*2.8*(2.*j-.63));
               v.a[25]=fmax(.00031,o.a[25]+d*1.4*(2.*x-.84));
               v.a[26]=fmax(2.00006,o.a[26]+d*3.3*(2.*w-1.));
           }
           v.a[22]=target-v.a[23]-v.a[24]-v.a[25]-v.a[26];
           if(v.a[22]<2.)return 0;
        }
        v.a[11]=p11/(1.-n);
        double d4=v.a[22]/a,d6=v.a[26]/n;
        A=H.a-d6*H.c;D=H.d-H.c*d4;B=H.b-H.a*d4-d6*D;
        if(!(fabs(B)>1.e-6))return 0;
        P=p70/a0+(q80+p90)/m0+(q100+p11)/n0-p11/n+o.a[6]*(1./a-1./a0);
        s=v.a[23];t=v.a[25];b=v.a[24]/m;
        // e0 + e1*x + e2*y + e3*x*y = 0, with x=q8,y=p9
        e0=s+b+t-B;e1=-s*(b+t);e2=-t*(b+s);e3=s*t*b;
        double f0=(1.-A)/a+(1.-D)/n-P*B, f1=-(b+t)/a-s/n+B/m;
        double f2=-t/a-(b+s)/n+B/m,f3=b*(t/a+s/n);
        double v0=e0*f2-f0*e2,v1=e0*f3+e1*f2-f0*e3-f1*e2,v2=e1*f3-f1*e3;
        if(fabs(v2)<1.e-23){
           if(!(fabs(v1)>1.e-23))return 0;
           sol[0]=-v0/v1;return 1;
        }
        double disc=fma(-4.*v2,v0,v1*v1);
        if(!(disc>=0.))return 0;
        double u=-.5*(v1+copysign(sqrt(disc),v1));
        sol[0]=u/v2;
        if(!u||!disc)return 1;
        sol[1]=v0/u;return 2;
    }
    DEV bool apply(Lens&v,double x,double&err){
       double d=e2+e3*x;
       if(!(fabs(d)>1.e-15))return false;
       double y=-(e0+e1*x)/d;
       double p=(1.-(b+t)*x-t*y+b*t*x*y-A)/B;
       double q=(1.-s*x-(b+s)*y+b*s*x*y-D)/B;
       v.a[7]=p/(1.-a);v.a[8]=x/(m-1.);v.a[9]=y/(1.-m);v.a[10]=q/(n-1.);
       err=p/a+(x+y)/m+q/n-P;
       return fabs(v.a[7])<.34&&fabs(v.a[8])<.34&&fabs(v.a[9])<.34&&fabs(v.a[10])<.34;
    }
    DEV double color(const Lens&v,const WHSeed&ref){
       return (walkH(v,0,nullptr).a-walkH(v,2,nullptr).a)-(ref.map[0].a-ref.map[2].a);
    }
    HDEV bool set(Lens&v,int k,double&err,double&ds,const WHSeed&ref){
       double x=sol[k],saved,dev;
       if(!apply(v,x,dev)||!(fabs(dev)<1.e-8))return false;
       step=0.;
       // The primary arm retains the original Petzval exactly.
       // Alternative uses bounded scalar Newton updates. It may also
       // retain partial corrections, recording signed Petzval drift.
       if(mode){
           double f=color(v,ref);saved=x;
           #pragma unroll 1
           for(int it=0;it<5;it++){
              if(fabs(f)<2.e-13)break;
              if(!apply(v,x+5.e-7,dev))break;
              double slope=(color(v,ref)-f)*2.e6;
              if(!(fabs(slope)>1.e-9))break;
              double q=x-fmax(-.012,fmin(.012,f/slope));
              bool ok=false;
              #pragma unroll 1
              for(int j=0;j<5;j++){
                  if(apply(v,q,dev)&&fabs(dev)<.0035){
                      double val=color(v,ref);
                      if(fabs(val)<fabs(f)){ok=true;f=val;x=q;break;}
                  }
                  q=(q+x)*.5;
              }
              if(!ok)break;
           }
           if(!apply(v,x,dev))return false;
           step=x-saved;
       }
       ds=color(v,ref);err=fabs(dev);
       return isfinite(ds);
    }
};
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
   Bilin r;
   int n=r.init(*source,v,*ref,idx,salt);
   if(!n){atomicAdd(stats,1);return;}
   counts[1]=1;counts[2]=n;counts[3]=n==2;
   double best=1.e50;
   #pragma unroll 1
   for(int g=0;g<n;g++){
       double mismatch,ds;
       if(!r.set(v,g,mismatch,ds,*ref))continue;
       double ttl=0.,distance=0.;
       for(int k=0;k<16;k++){
           ttl+=v.a[k+16];
           distance+=sq(10.*(v.a[k]-source->a[k]))+sq(.1*(v.a[16+k]-source->a[16+k]));
       }
       if(!(isfinite(distance)))continue;
       best=fmin(best,sqrt(distance));
       counts[4]++;
       double err=walkH(v,1,nullptr).err(ref->map[1]);
       if(!(err<1.e-8&&mismatch<(mode?.003501:2.e-9)))continue;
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
       row[7]=mismatch;row[8]=err;row[9]=sqrt(distance);row[10]=r.step;
       row[11]=r.band;row[12]=ttl;row[13]=g;row[14]=ds;
       row[15]=color;row[16]=n;row[17]=idx;
       pool[base+g]=v;
   }
   if(idx<112)closure[idx]=best;
   for(int k=0;k<WHK;k++)if(counts[k])atomicAdd(stats+k,counts[k]);
}
