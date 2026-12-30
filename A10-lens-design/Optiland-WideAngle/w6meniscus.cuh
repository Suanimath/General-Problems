// Front E2 rear and E3 front as a close curved air meniscus.
// At given curvatures, gap, E1 and E3 thickness, recover BOTH possible
// E2 thicknesses while holding total length, the transfer to the pupil
// and the Petzval sum up to the pupil. The old lens remains unchanged.
struct Meniscus {
    double a,n,m,b,g2,q3,p4,P,total,center,sol[2];
    WHMap M,K;
    DEV double poly(double t)const{
        double h=t/n,g=total-t;
        double B=K.b-h*K.d,A=K.a-h*K.c,D=K.d;
        return (g*(B-g-b*A)+B*(b+g-B))/a+b*(B-b-g*D)/n+b*g*B*(q3/n+p4/m-P);
    }
    HDEV int init(const Lens&orig,const Lens&v){
        a=v.n[1];n=v.n[4];m=v.n[7];
        b=v.a[16]/a;g2=v.a[19];
        q3=(1.-n)*v.a[3];p4=(m-1.)*v.a[4];
        double u=1.;
        M={1.,0.,0.,1.};P=0.;total=-v.a[16]-g2-v.a[20];
        for(int j=0;j<=4;j++){
            double w=j%2?1.:dindex(orig,j,1),p=(w-u)*orig.a[j];
            M.put(p,orig.a[16+j]/w);P+=p/(w*u);u=w;total+=orig.a[16+j];
        }
        if(!(total>2.+.0003))return 0;
        K=M;K.put(0.,-v.a[20]/m);K.put(-p4,-g2);K.put(-q3,0.);
        center=.5*total;
        double z=poly(center),pos=poly(total),neg=poly(0.);
        double c=.5*(pos+neg)-z,l=.5*(pos-neg);
        if(fabs(c)<1.e-15){
           if(fabs(l)<1.e-15)return 0;
           sol[0]=center*(1.-z/l);return 1;
        }
        double d=fma(-4.*c,z,l*l);
        if(!(d>=0.))return 0;
        double r=-.5*(l+copysign(sqrt(d),l));
        sol[0]=center*(1.+r/c);
        if(!d||!r)return 1;
        sol[1]=center*(1.+z/r);return 2;
    }
    HDEV bool fill(Lens&v,double t,double&er,double&pe){
        double h=t/n,g=total-t;
        double B=K.b-h*K.d,A=K.a-h*K.c,D=K.d;
        if(!(g>.0001&&t>1.995&&fabs(B)>1.e-8))return false;
        double p0=(B-g-b*A)/(b*B),q1=(b+g-B)/(b*g),p2=(B-b-g*D)/(g*B);
        v.a[0]=p0/(a-1.);v.a[1]=q1/(1.-a);v.a[2]=p2/(n-1.);
        v.a[17]=g;v.a[18]=t;
        WHMap R={1.,0.,0.,1.};
        R.put(p0,b);R.put(q1,g);R.put(p2,h);R.put(q3,g2);R.put(p4,v.a[20]/m);
        er=R.err(M);pe=fabs((p0+q1)/a+(p2+q3)/n+p4/m-P);
        return er<1.e-9&&isfinite(er+pe+p0+q1+p2);
    }
};
KERNEL void menScan(const Lens*source,const double*table,const int*ok,int n,int count,int off,int style,
                      int gapMode,int shape,unsigned salt,int*stats,double*rec,Lens*bank,double*test,int*mat){
   int id=off+blockIdx.x*blockDim.x+threadIdx.x;
   if(id>=count)return;
   double*line=rec+2*WHD*id;
   for(int k=0;k<2;k++){line[k*WHD]=line[k*WHD+1]=1.e40;mat[2*id+k]=-1;}
   Lens v=*source;
   int cc[WHK]={};cc[0]=1;
   unsigned s=unsigned(id?1+(id-1)/n:0)*44759287u+salt*881179u+103u;
   whrand(s);whrand(s);
   int glass=id?(id-1)%n:-1;
   double freeT=0.;
   if(id){
       if(!ok[glass])return;
       for(int w=0;w<3;w++){
           v.n[3+w]=table[6*glass+w];v.al[3+w]=table[6*glass+3+w];
       }
       double e=whrand(s),x=whrand(s),y=whrand(s),z=whrand(s);
       double r1=whrand(s),r2=whrand(s),r3=whrand(s);
       const double lo[]={-.05,-.029,-.092,.0004};
       const double hi[]={-.023,-.003,-.050,.046};
       v.a[4]=lo[shape]+x*(hi[shape]-lo[shape]);
       double delta=(gapMode==0?0.:gapMode==1?.005:.024)*(2.*y-1.);
       v.a[3]=v.a[4]+delta;
       double radius=5.6+1.1*r3;
       double req=sag(v.a[3],radius)-sag(v.a[4],radius);
       v.a[19]=.00031+fmax(0.,req)+(gapMode==2?1.35:.038)*z*z;
       v.a[16]=2.00006+.95*e*e*e*e;
       v.a[20]=2.00006+.61*r1*r1*r1*r1;
       freeT=4.+9.*r2;
   }
   Meniscus A;
   int nreal=A.init(*source,v);
   int roots=id&&style?1:nreal;
   cc[1]=nreal>0;cc[2]=nreal;cc[3]=nreal==2;
   double error=1.e70;
   #pragma unroll 1
   for(int j=0;j<roots;j++){
       double er,pe;
       if(!A.fill(v,id&&style?freeT:A.sol[j],er,pe))continue;
       if((!style||!id)&&pe>1.e-10)continue;
       cc[4]++;
       if(!id){
          double d=fmax(er,pe);
          for(int k=0;k<5;k++)d=fmax(d,fmax(fabs(v.a[k]-source->a[k]),fabs(v.a[16+k]-source->a[16+k])));
          error=fmin(error,d);continue;
       }
       if(!(fabs(v.a[0])<.082&&fabs(v.a[1])<.082&&fabs(v.a[2])<.162&&fabs(v.a[3])<.144
            &&v.a[18]>=2.00005&&v.a[17]>=.00029))continue;
       cc[5]++;
       if(v.a[16]+sag(v.a[1],12.)-sag(v.a[0],12.)<0.)continue;
       if(v.a[18]+sag(v.a[3],6.6)-sag(v.a[2],6.6)<0.)continue;
       cc[6]++;
       double u[NZ];encode(v,u);chart(v,u);
       double p[9];
       if(!probeF(v,p,cc[7],cc[8]))continue;
       cc[9]++;
       if(p[1]<-.12||p[2]<-.82||p[3]>.085||!(p[0]<.44))continue;
       cc[10]++;
       double cost=sq(p[0])+sq(.11*fmin(0.,p[2]))+sq(.67*fmin(0.,p[1]))+sq(2.*fmax(0.,p[3]-.019998));
       double*r=line+j*WHD;
       r[0]=cost;r[1]=cost+sq(2.*pe)-.0015*p[5];
       for(int k=0;k<9;k++)r[k+2]=p[k];
       r[11]=glass;r[12]=v.a[18];r[13]=v.a[19];r[14]=pe;r[15]=er;r[16]=v.a[4];r[17]=v.a[3];
       mat[2*id+j]=glass;bank[2*id+j]=v;
   }
   if(id==0)*test=error;
   for(int i=0;i<WHK;i++)if(cc[i])atomicAdd(stats+i,cc[i]);
}

