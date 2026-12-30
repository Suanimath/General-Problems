// E5-E7, E6-E8. Same directed reduction, same exterior spaces, same
// material tuple for both Petzval and unrestricted two-power trials.
constexpr int WRF=25,WRN=12;
HDEV void wrLoad(const Lens&l,int j,int rev,const int*ids,O6Three&z){
   for(int i=0;i<6;i++)z.c[i]=l.a[j+i];
   for(int i=0;i<5;i++)z.t[i]=l.a[16+j+i];
   for(int i=0;i<9;i++)z.index[i]=l.n[3*(j/2)+i];
   for(int i=0;i<3;i++)z.id[i]=ids[j/2+i];
   if(rev)z.turn();
}
HDEV void wrRecord(const Lens&l,int j,int rev,const double*cat,const O6Reflow&f,
                  Lens&v,int*ids){
   v=l;O6Three a=f.z;if(rev)a.turn();
   for(int i=0;i<6;i++)v.a[j+i]=a.c[i];
   for(int i=0;i<5;i++)v.a[16+j+i]=a.t[i];
   v.a[16+j-1]+=rev?f.right:f.x;
   v.a[16+j+5]+=rev?f.x:f.right;
   for(int i=0;i<3;i++){
       int k=i+j/2;
       ids[i]=a.id[i];const double*g=cat+6*a.id[i];
       for(int w=0;w<3;w++){v.n[3*k+w]=g[w];v.al[3*k+w]=g[w+3];}
   }
}
DEV double wrDraw(unsigned&r,double current,int k){
   double u=whrand(r),v=whrand(r);
   if(k==0)return 0.;
   double spare=fmax(0.,current-whmin(k));
   if(u<.52)return -spare*(u<.18?1.:v);
   if(u<.60)return 0.;
   return (u<.83?1.:5.)*v*v;
}
DEV int wrId(unsigned&r,int n,int active,const int*shortlist,int count,int grey,int family){
   double p=whrand(r);
   if(family==0)return active;
   if(p<.18)return active;
   if(p<.32)return grey;
   if(p<.58)return int(whrand(r)*n);
   return shortlist[int(whrand(r)*count)];
}
KERNEL void wrSample(const Lens*start,const WHSeed*ref,const int*ids,const double*cat,
       const int*shortlist,int count,int n,int grey,int group,int mode,
       unsigned salt,int offset,int total,double*stats,int*st,double*summary){
    int t=offset+blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=total)return;
    const Lens&base=*start;
    int j=group<2?8:10,rev=group&1;
    O6Three old;wrLoad(base,j,rev,ids,old);
    unsigned rng=unsigned(t+1)*239402383u+salt*1469598103u+unsigned(group)*5739619u;
    if(!rng)rng=104811;
    whrand(rng);whrand(rng);
    int left=rev?j+5:j-1,right=rev?j-1:j+5;
    double x=wrDraw(rng,base.a[16+left],left),last=wrDraw(rng,base.a[16+right],right);
    O6Reflow f;f.z=old;
    for(int k=0;k<3;k++){
       int element=j/2+(rev?2-k:k);
       int a=wrId(rng,n,old.id[k],shortlist,count,grey,mode);
       if(mode==2&&element==4)a=grey;
       if(mode==3&&element==7)a=grey;
       f.z.replace(k,a,cat+6*a);
    }
    int hits[WRN]={};hits[0]=1;
    for(int arm=0;arm<2;arm++)summary[(arm*total+t)*WRF]=1.e40;
    if(!f.collapse(old,x,last)){atomicAdd(st,1);atomicAdd(st+WRN,1);return;}
    hits[1]=1;
    double sig=whrand(rng),hole=whrand(rng),share=whrand(rng);
    double s=whrand(rng);
    if(s<.3)sig=.998+.002*sig;
    if(s>.7)hole=hole*hole*hole;
    if(!f.lengths(old,sig,hole,share)){
       for(int arm=0;arm<2;arm++){atomicAdd(st+arm*WRN,1);atomicAdd(st+arm*WRN+1,1);}
       return;
    }
    hits[2]=1;
    double dx=.018+.128*whrand(rng),freepower=(2.*whrand(rng)-1.)*dx;
    for(int arm=0;arm<2;arm++){
       for(int k=3;k<WRN;k++)hits[k]=0;
       double root[2]={freepower,-freepower};
       int nr=arm?f.powers(root):2;
       hits[3]=nr;
       double*row=summary+(arm*total+t)*WRF;
       for(int r=0;r<nr;r++){
           if(!f.restore(root[r]))continue;
           hits[4]++;
           double err=f.closure(old,1),ttl=fabs(f.z.length()+f.x+f.right-old.length());
           if(!(err<1.e-8&&ttl<2.e-9&&(!arm||fabs(f.price)<2.e-9)))continue;
           hits[5]++;
           Lens v;int y[3];wrRecord(base,j,rev,cat,f,v,y);
           double z[NZ];encode(v,z);chart(v,z);
           double err2=walkH(v,1,nullptr).err(ref->map[1]),dist=0.;
           if(!(err2<2.e-8))continue;
           hits[6]++;
           for(int k=j;k<j+6;k++)dist+=sq(10.*(v.a[k]-base.a[k]));
           if(!(dist>1.e-10))continue;
           double pd[5];
           if(!finiteH(v,*ref,pd,hits[7]))continue;
           hits[8]++;
           if(pd[1]>=0.&&pd[2]>=0.&&pd[3]<.019998)hits[9]++;
           if(!(pd[1]>-.075&&pd[2]>-.9&&pd[3]<.10))continue;
           hits[10]++;
           double merit=sq(pd[0])+sq(1.25*fmin(0.,pd[1]))+sq(.08*fmin(0.,pd[2]))+
                        sq(1.7*fmax(0.,pd[3]-.019998));
           if(!(merit<row[0]))continue;
           row[0]=merit;for(int k=0;k<5;k++)row[k+1]=pd[k];
           row[6]=err;row[7]=err2;row[8]=ttl;row[9]=f.price;row[10]=sqrt(dist);
           row[11]=x;row[12]=last;row[13]=sig;row[14]=hole;row[15]=share;row[16]=root[r];
           for(int k=0;k<3;k++)row[17+k]=f.z.id[k];
           row[20]=r;row[21]=nr;row[22]=t;row[23]=f.y;row[24]=f.l;
       }
       hits[11]=row[0]<1.e20;
       if(hits[11]){maxpos(stats+3*arm,row[6]);maxpos(stats+3*arm+1,row[7]);maxpos(stats+3*arm+2,row[8]);}
       for(int k=0;k<WRN;k++)if(hits[k])atomicAdd(st+arm*WRN+k,hits[k]);
    }
}
KERNEL void wrKeep(const Lens*start,const int*ids,const double*cat,int group,int n,int keep,
          const double*summary,double*diag,Lens*out,int*chosen,int*outids,int*bad){
   int arm=blockIdx.x,t=threadIdx.x;
   int j=group<2?8:10,rev=group&1;
   __shared__ double score[128];__shared__ int code[128],prev[16];
   for(int m=0;m<keep;m++){
      double best=1.e30;int who=-1;
      for(int k=t;k<n;k+=blockDim.x){
         const double*row=summary+WRF*(arm*n+k);double p=row[0];
         if(p>=best)continue;
         for(int h=0;h<m;h++)if(prev[h]>=0){
            if(k==prev[h])p=1.e40;
            const double*r=summary+WRF*(arm*n+prev[h]);
            if(row[17]==r[17]&&row[18]==r[18]&&row[19]==r[19])p+=.001;
         }
         if(p<best){best=p;who=k;}
      }
      code[t]=who;score[t]=best;__syncthreads();
      for(int k=64;k;k>>=1){
         if(t<k&&score[t+k]<score[t]){score[t]=score[t+k];code[t]=code[t+k];}
         __syncthreads();
      }
      if(!t){
         int k=code[0],location=2*m+arm;chosen[location]=prev[m]=k;
         if(k>=0){
            const double*row=summary+WRF*(arm*n+k);
            for(int i=0;i<WRF;i++)diag[location*WRF+i]=row[i];
            O6Three old;wrLoad(*start,j,rev,ids,old);
            O6Reflow f;f.z=old;
            for(int i=0;i<3;i++)f.z.replace(i,int(row[17+i]),cat+6*int(row[17+i]));
            if(!f.collapse(old,row[11],row[12])||!f.lengths(old,row[13],row[14],row[15])||
                 !f.restore(row[16])||!(f.closure(old,1)<1.e-8)){atomicAdd(bad,1);}
            else{
               Lens v;int y[3];wrRecord(*start,j,rev,cat,f,v,y);
               double z[NZ];encode(v,z);chart(v,z);
               for(int i=0;i<8;i++)outids[8*location+i]=i>=j/2&&i<j/2+3?y[i-j/2]:ids[i];
               out[location]=v;
            }
         }
      }
      __syncthreads();
   }
}
