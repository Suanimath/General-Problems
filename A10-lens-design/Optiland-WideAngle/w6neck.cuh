// G=T(t6/n)L(q10)T(g)L(p9)T(t5/m). S and P fix g, then two roots.
struct Neck {
    double g,k,T,P,A,B,D,m,n,p9[2],target,step;
    int band;
    HDEV int init(const Lens&o,Lens&v,const WHSeed&ref,int i,unsigned salt){
        double a=o.n[10],m0=o.n[13],n0=o.n[16];
        if(v.n[10]!=a)return 0;
        m=v.n[13];n=v.n[16];
        double p70=(1.-a)*o.a[7],q80=(m0-1.)*o.a[8];
        double p90=(1.-m0)*o.a[9],q100=(n0-1.)*o.a[10],p11=(1.-n0)*o.a[11];
        WHMap H={1.,0.,0.,1.};
        H.put(0.,o.a[22]/a);H.put(p70,o.a[23]);H.put(q80,o.a[24]/m0);
        H.put(p90,o.a[25]);H.put(q100,o.a[26]/n0);
        double t=o.a[22],l=o.a[23];
        double K0=p70+q80-l*p70*q80;
        double p=p70,q=q80;
        target=o.a[22]+o.a[23]+o.a[24]+o.a[25]+o.a[26];
        step=0.;band=(i>>1)&7;
        if(i>=112){
           unsigned r=(1u+(i>>1))*360431u+90411493u*(5827u+salt);
           if(!r)r=735u;
           whrand(r);whrand(r);
           double amp[]={.006,.023,.064,.125,.25,.5,.9,1.6};
           double s=amp[band],w=whrand(r),z=whrand(r),a0=whrand(r);
           double j=whrand(r),b=whrand(r);
           double K=K0+((i&1)?s*.030*(2.*w-1.):0.);
           step=K-K0;
           double c8=o.a[8]+s*.071*(2.*z-1.);
           double c7=o.a[7];
           q=(m-1.)*c8;
           double R=sqrt(ref.R4);
           double slack=fmax(.00031,o.a[23]+s*.88*(2.*a0-.60));
           if(j<.46)slack=fmax(.00031,o.a[23]*(1.+s*(2.*a0-1.)));
           for(int h=0;h<6;h++){
              p=(K-q)/(1.-l*q);c7=p/(1.-a);
              l=slack+fmax(0.,sag(c7,R)-sag(c8,R));
           }
           p=(K-q)/(1.-l*q);c7=p/(1.-a);
           double center=o.a[22]+o.a[23]-l;
           if(j>.68)center=o.a[22];
           t=center+s*3.8*(2.*b-1.);
           double edge=1.00005+sag(o.a[6],R)-sag(c7,R);
           if(j<.25)t=fmax(edge,t);
           if(!(t>=2.&&t+l<target-3.999&&fabs(c7)<.26&&fabs(c8)<.26))return 0;
        }
        v.a[7]=p/(1.-a);v.a[8]=q/(m-1.);v.a[11]=p11/(1.-n);
        v.a[22]=t;v.a[23]=l;
        WHMap f={1.,0.,0.,1.};f.put(0.,t/a);f.put(p,l);f.put(q,0.);
        A=H.a*f.d-H.b*f.c;B=H.b*f.a-H.a*f.b;
        k=H.d*f.c-H.c*f.d;D=H.d*f.a-H.c*f.b;
        T=target-t-l;
        P=(p70-p)/a+(q80+p90)/m0+(q100+p11)/n0-q/m-p11/n;
        double den=k-m*n*P;
        if(!(fabs(den)>1.e-13))return 0;
        g=(k*T-m*(1.-D)-n*(1.-A))/den;
        if(!(g>1.e-6&&g<T-3.99999))return 0;
        double x=n*g,y=m-n-g*m*n*P,z=m*(n*P-k);
        double d=fma(-4.*x,z,y*y);
        if(!(d>=0.))return 0;
        double u=-.5*(y+copysign(sqrt(d),y));
        p9[0]=u/x;
        if(u==0.||d==0.)return 1;
        p9[1]=z/u;
        return 2;
    }
    DEV bool set(Lens&v,int j,double&err,double&errS){
        double p=p9[j],q=n*(P-p/m);
        double t5,t6;
        if(fabs(k)>1.e-6){
           t5=m*(1.-D-g*q)/k;t6=n*(1.-A-g*p)/k;
        }else{
           double b=1.-g*p-m*D/n;
           if(!(fabs(b)>1.e-13))return false;
           t5=m*(B-g-(T-g)*D/n)/b;t6=T-g-t5;
        }
        v.a[9]=p/(1.-m);v.a[10]=q/(n-1.);
        v.a[24]=t5;v.a[25]=g;v.a[26]=t6;
        err=fabs(P-p/m-q/n);errS=fabs(t5+g+t6-T);
        return t5>=2.&&t6>=2.&&fabs(v.a[9])<.3&&fabs(v.a[10])<.3;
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
   Neck r;
   int n=r.init(*source,v,*ref,idx,salt);
   if(!n){atomicAdd(stats,1);return;}
   counts[1]=1;counts[2]=n;counts[3]=n==2;
   double best=1.e50;
   #pragma unroll 1
   for(int g=0;g<n;g++){
       double mismatch,ds;
       if(!r.set(v,g,mismatch,ds))continue;
       double ttl=0.,distance=0.;
       for(int k=0;k<16;k++){
           ttl+=v.a[k+16];
           distance+=sq(10.*(v.a[k]-source->a[k]))+sq(.1*(v.a[16+k]-source->a[16+k]));
       }
       if(!(ds<1.e-7&&isfinite(distance)))continue;
       best=fmin(best,sqrt(distance));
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
       row[7]=mismatch;row[8]=err;row[9]=sqrt(distance);row[10]=r.step;
       row[11]=r.band;row[12]=ttl;row[13]=g;row[14]=ds;
       row[15]=color;row[16]=n;row[17]=idx;
       pool[base+g]=v;
   }
   if(idx<112)closure[idx]=best;
   for(int k=0;k<WHK;k++)if(counts[k])atomicAdd(stats+k,counts[k]);
}
