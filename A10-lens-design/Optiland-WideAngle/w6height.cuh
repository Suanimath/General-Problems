// E5-E8: keep the full transfer to the sensor including both terminal
// spaces and the d-line Petzval sum. There is no auxiliary refractor.
#define HDEV __device__ __noinline__
struct WHMap {
 double a,b,c,d;
 DEV void put(double p,double g){
   c-=p*a; d-=p*b; a+=g*c; b+=g*d;
 }
 DEV double err(const WHMap&r)const{
   return fmax(fmax(fabs(a-r.a),fabs(d-r.d)),fmax(.04*fabs(b-r.b),25.*fabs(c-r.c)));
 }
};
constexpr int WHN=54,WHK=11,WHD=18;
struct WHSeed {
   OHeight<8> old;
   double slopes[7],petz,integral;
   WHMap map[3];
   Hit rays[WHN]; // E4 rear hits, coordinates in its vertex frame
   double R4;
};
DEV double dindex(const Lens&l,int k,int w){return l.n[3*(k>>1)+w];}
HDEV WHMap walkH(const Lens&l,int wave,WHSeed*rec){
  WHMap M={1.,0.,0.,1.};double n=1.,sum=0.;
  #pragma unroll 1
  for(int j=0;j<16;j++)if(j!=5){
      double m=(j&1)?1.:dindex(l,j,wave),phi=(m-n)*l.a[j],b=l.a[16+j]/m;
      if(rec&&j>=8){
          rec->old.h[j-8]=M.a;rec->old.w[j-8]=1./(m*n);
          if(j==8)rec->old.in=M.c;
          if(j<15)rec->old.b[j-8]=b;
          sum+=phi/(m*n);
      }
      M.put(phi,b);
      if(rec&&j>=8&&j<15)rec->slopes[j-8]=M.c;
      n=m;
  }
  if(rec){
      rec->petz=sum;rec->old.out=M.c;
      rec->integral=rec->old.shear();
  }
  return M;
}
KERNEL void prepareH(const Lens*l,WHSeed*ref,int*bad,double*values){
    int i=threadIdx.x;
    if(i==0){
       ref->map[1]=walkH(*l,1,ref);
       ref->map[0]=walkH(*l,0,nullptr);
       ref->map[2]=walkH(*l,2,nullptr);
       for(int k=0;k<8;k++){
          values[k]=ref->old.h[k];
          if(!(values[k]>0.))atomicAdd(bad,1);
       }
       values[8]=ref->integral;values[9]=ref->petz;
       double p[8];values[10]=ref->old.restore(p)-ref->petz;
       values[11]=ref->map[1].a;
    }
    if(i>=WHN)return;
    int k=i%6,field=i/18;
    double x=k==3?1.:k>3?.57:0.;
    double y=k==1?1.:k==2?-1.:k==4?.70:k==5?-.70:0.;
    double h[16],step=1.e3;int reps=0;
    if(!shoot(*l,(i/6)%3,field==0?0.:field==1?20.:30.,x,y,ref->rays[i],h,step,reps)){
        atomicAdd(bad,1);return;
    }
    maxpos(&ref->R4,fmax(sq(l->a[32]),fmax(h[4],h[7])));
}
DEV double whrand(unsigned&v){
    v^=v<<13;v^=v>>17;v^=v<<5;return double(v)*2.3283064365386962890625e-10;
}
DEV double whmin(int k){return k==15?12.00006:k&1?.0003:2.00006;}
HDEV bool height_base(int trial,unsigned salt,const Lens &old,Lens &z,const WHSeed &r,
                         OHeight<8>&o,int&i,int&j,OHPair&eq,double&span){
    int num=trial%15;i=1;
    while(num>=6-i){num-=6-i;i++;}
    j=i+1+num;
    unsigned rng=(trial+1)*362437u+911382323u*salt+2463534242u;
    if(!rng)rng=535741u;
    whrand(rng);whrand(rng);
    double spans[]={.012,.046,.11,.22,.36,.62,.94,1.35};
    span=trial<15?0.:spans[(trial/15)&7];
    // Divide only the slack in the total track. Both outside air spaces
    // take part in the exchange and are part of the first-order equality.
    double budget=0.,d=0.;
    #pragma unroll
    for(int k=7;k<=15;k++){
        double rem=fmax(0.,old.a[k+16]-whmin(k));
        budget+=rem;
        double v=(rem+span*((k&1)?.21:.32)*whrand(rng))*exp(1.35*span*(2.*whrand(rng)-1.));
        z.a[k+16]=v;d+=v;
    }
    if(!(d>0.))return false;
    for(int k=7;k<=15;k++)z.a[k+16]=span?whmin(k)+budget*z.a[k+16]/d:old.a[k+16];
    double first=z.a[23]-old.a[23],last=z.a[31]-old.a[31];
    o.in=r.old.in;o.out=r.old.out;
    o.h[0]=r.old.h[0]+first*o.in;o.h[7]=r.old.h[7]-last*o.out;
    if(!(o.h[0]>.01&&o.h[7]>.01))return false;
    double Z=r.integral-first/(o.h[0]*r.old.h[0])-last/(o.h[7]*r.old.h[7]);
    double slopes[7],H=o.h[0],W=0.;
    for(int k=0;k<8;k++){
        o.w[k]=1./dindex(z,k+8,1);
        if(k<7){
            o.b[k]=z.a[24+k]*((k&1)?1.:o.w[k]);
            slopes[k]=r.slopes[k]+.062*span*(2.*whrand(rng)-1.);
            H+=o.b[k]*slopes[k];W+=o.b[k];
        }
    }
    double adjust=(o.h[7]-H)/W;
    for(int k=0;k<6;k++)o.h[k+1]=o.h[k]+o.b[k]*(slopes[k]+adjust);
    return o.equation(i,j,Z,r.petz,eq);
}
// Trace the identical input bundle after the last fixed surface. Upstream
// material, true stop and launch conditions have not been changed.
HDEV bool finiteH(const Lens&z,const WHSeed&r,double*res,int &nr){
    double R[8]={},score=0.,slack=1.e10,dist=0.,tmin=1.,edge=1.e30;
    #pragma unroll 1
    for(int f=0;f<3;f++){
        double ysum=0.,sum=0.;
        #pragma unroll 1
        for(int a=0;a<18;a++){
           const Hit&v=r.rays[18*f+a];
           int w=a/6;
           double x=v.x,y=v.y,z0=v.s-z.a[23],u=v.u,l=v.v,p=sqrt(1.-u*u-l*l),n=1.,logA=v.logA;
           nr++;
           #pragma unroll 1
           for(int k=8;k<16;k++){
              double c=z.a[k],m=(k&1)?1.:dindex(z,k,w);
              double h=z0-.5*c*(x*x+y*y+z0*z0),B=p-c*(x*u+y*l+z0*p),arg=B*B+2*c*h;
              if(!(arg>0.))return false;
              double dt=B>0.?-2*h/(B+sqrt(arg)):(B-sqrt(arg))/c;
              if(!(dt>=-.35))return false;
              edge=fmin(edge,dt);
              x+=u*dt;y+=l*dt;z0+=p*dt;
              R[k-8]=fmax(R[k-8],x*x+y*y);
              double nx=-c*x,ny=-c*y,nz=1.-c*z0,ct=nx*u+ny*l+nz*p;
              double ratio=n/m,D=1.-sq(ratio)*(1.-ct*ct);
              if(!(D>0.&&ct>0.&&nz>0.))return false;
              double q=sqrt(D)-ratio*ct;
              u=ratio*u+q*nx;l=ratio*l+q*ny;p=ratio*p+q*nz;
              if(!(p>0.))return false;
              if(k&1)logA-=.5*z.al[3*(k>>1)+w]*dt;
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
    for(int i=0;i<8;i+=2)R[i]=R[i+1]=sqrt(fmax(R[i],R[i+1]))*1.00001+.00012;
    for(int i=0;i<8;i++)slack=fmin(slack,.999954-fabs(z.a[i+8])*R[i]);
    double R4=sqrt(r.R4)*1.00001+.00012;
    for(int k=7;k<=14;k++){
        double rho=fmin(k==7?R4:R[k-8],R[k-7]);
        double thick=z.a[16+k]+sag(z.a[k+1],rho)-sag(z.a[k],rho);
        edge=fmin(edge,thick-(k&1?.0003:1.00006));
    }
    res[0]=sqrt(score);res[1]=slack;res[2]=edge;res[3]=dist;res[4]=tmin;
    return isfinite(score);
}

DEV double dmap(const WHMap&T,const WHMap&base){
    return sq(3.10*(T.a-base.a))+sq(.577350269189626*(T.b-base.b))
      +sq(6.*(T.c-base.c))+sq(.8*(T.d-base.d));
}
// Every scan has exactly the same set of first-order matches in each
// ranking. Record count and reason for candidates dropped before the OTF.
KERNEL void generateH(int offset,int total,unsigned salt,const Lens*anchors,const Lens*targets,
       const WHSeed*ref,int*stats,double*summary,Lens*samples,double*closure){
   int id=offset+blockIdx.x*blockDim.x+threadIdx.x;
   if(id>=total)return;
   const Lens&old=*anchors;
   double*record=summary+(2*id)*WHD;
   #pragma unroll
   for(int k=0;k<2;k++){record[WHD*k]=1.e40;record[WHD*k+1]=1.e40;}
   int counts[WHK]={};counts[0]++;
   Lens v=*targets;
   OHeight<8> heights;
   OHPair eq;
   int i,j;
   double span;
   if(!height_base(id,salt,old,v,*ref,heights,i,j,eq,span)){atomicAdd(stats,1);return;}
   counts[1]++;
   double xx[2],yy[2],minimum;
   int n=eq.solve(xx,yy,minimum);
   counts[2]+=n;counts[3]+=(n==2);
   double base_delta=1.e30;
   #pragma unroll 1
   for(int g=0;g<n;g++){
       heights.h[i]=xx[g];heights.h[j]=yy[g];
       double p[8],petz=heights.restore(p),curved=0.,distance=0.;
       for(int k=0;k<8;k++){
          double nd=dindex(v,k+8,1);
          double c=p[k]/(k&1?1.-nd:nd-1.);
          v.a[k+8]=c;
          curved=fmax(curved,fabs(c));
          distance+=sq(10.*(c-old.a[k+8]));
       }
       base_delta=fmin(base_delta,sqrt(distance));
       if(!(curved<.35&&isfinite(distance)))continue;
       counts[4]++;
       WHMap M=walkH(v,1,nullptr);
       double err=M.err(ref->map[1]),perr=petz-ref->petz;
       if(!(err<1.e-8&&fabs(perr)<2.e-9))continue;
       counts[5]++;
       if(distance<1.e-12)continue;
       double x[NZ];encode(v,x);chart(v,x);
       // chart() can only update optical auxiliaries and the reconstructed
       // terminal curvature. Verify both invariants after the projection.
       double dp=(1.-v.n[22])*(v.a[15]-p[7]/(1.-v.n[22]))/v.n[22];
       perr+=dp;
       err=walkH(v,1,nullptr).err(ref->map[1]);
       if(!(err<1.e-8&&fabs(perr)<2.e-9))continue;
       counts[6]++;
       double diag[5];bool trace=finiteH(v,*ref,diag,counts[7]);
       if(!trace)continue;
       counts[8]++;
       if(diag[1]>=0.&&diag[2]>=0.&&diag[3]<=.019998)counts[9]++;
       if(diag[1]<-.075||diag[2]<-.9||diag[3]>.10)continue;
       counts[10]++;
       WHMap F=walkH(v,0,nullptr),C=walkH(v,2,nullptr);
       double color=dmap(F,ref->map[0])+dmap(C,ref->map[2]);
       double penalty=sq(1.25*fmin(0.,diag[1]))+sq(.08*fmin(0.,diag[2]))+sq(1.7*fmax(0.,diag[3]-.019998));
       double*row=record+WHD*g;
       row[0]=color+penalty;
       row[1]=sq(diag[0])+penalty;
       for(int k=0;k<5;k++)row[2+k]=diag[k];
       row[7]=perr;row[8]=err;row[9]=sqrt(distance);row[10]=span;
       row[11]=i;row[12]=j;row[13]=g;row[14]=minimum;
       row[15]=color;row[16]=n;row[17]=id;
       samples[2*id+g]=v;
   }
   if(id<15)closure[id]=base_delta;
   for(int k=0;k<WHK;k++)if(counts[k])atomicAdd(stats+k,counts[k]);
}
KERNEL void verifyH(const double*c,int*bad){
   int t=threadIdx.x;if(t<15&&!(c[t]>=0.&&c[t]<2.e-6))atomicAdd(bad,1);
}
// Interleave the matrix-control and the finite-pupil screen, retaining
// the opposite root sign when possible. Negative row = no available seed.
KERNEL void retainH(int n,int keep,const double*summary,const Lens*bank,
               int*which,double*diagnostic,Lens*out){
   int arm=blockIdx.x,t=threadIdx.x;
   __shared__ double best[128];__shared__ int id[128],previous[16];
   for(int k=0;k<keep;k++){
       double score=1.e32;int l=-1;
       for(int i=t;i<n;i+=blockDim.x){
           const double*rec=summary+WHD*i;double w=rec[arm];
           if(w>=1.e30)continue;
           for(int j=0;j<k;j++)if(previous[j]>=0){
              int prev=previous[j];
              if(i==prev)w=1.e35;
              if(k==1&&i%2==prev%2)w+=1.e2;
              if(k>1&&rec[11]==summary[prev*WHD+11]&&rec[12]==summary[prev*WHD+12])w+=1.e1;
           }
           if(w<score){score=w;l=i;}
       }
       best[t]=score;id[t]=l;__syncthreads();
       for(int d=64;d;d>>=1){
           if(t<d&&best[t+d]<best[t]){best[t]=best[t+d];id[t]=id[t+d];}
           __syncthreads();
       }
       if(!t){
           int r=2*k+arm,j=id[0];previous[k]=j;which[r]=j;
           if(j>=0){
              out[r]=bank[j];
              for(int i=0;i<WHD;i++)diagnostic[r*WHD+i]=summary[j*WHD+i];
           }
       }
       __syncthreads();
   }
}
