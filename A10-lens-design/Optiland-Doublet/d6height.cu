// Exhaust the ordered catalogue with fixed d-line map and Petzval data.
// In one family the two physical thicknesses are kept, in the other we
// keep the two reduced translations. Both families use the original gap.
#define DHK extern "C" __global__
#define DHD __device__ __noinline__
constexpr int HD_LEDGER=14;
struct DHRef {
   double Z,P,axis,f;
   Matrix6 M,F,C;
   __device__ void make(const double*o,const double*g){
       M=train6(o,g[1],g[4]);F=train6(o,g[0],g[3]);C=train6(o,g[2],g[5]);
       Z=M.b/M.a;axis=o[7];f=-1./M.c;
       P=(1.-1./g[1])*(o[0]-o[1])+(1.-1./g[4])*(o[2]-o[3]);
       F.space(axis);C.space(axis);
   }
};
struct DHGeometry{
   OHeight<4> H;
   OHPair eq;
   double thickness1,thickness2,x[2],y[2],low;
   DHD int solve(const DHRef&r,const double*o,const double*base,const double*g,int family){
       const double n=g[1],m=g[4];
       H.h[0]=1.;H.h[3]=r.M.a;H.in=0.;H.out=r.M.c;
       H.w[0]=H.w[1]=1./n;H.w[2]=H.w[3]=1./m;
       H.b[0]=o[4]/(family?base[1]:n);
       H.b[1]=o[5];H.b[2]=o[6]/(family?base[4]:m);
       thickness1=H.b[0]*n;thickness2=H.b[2]*m;
       if(!H.equation(1,2,r.Z,r.P,eq))return 0;
       return eq.adjacent(x,y,low);
   }
   DHD bool recover(int j,const DHRef&r,const double*G,double*S,double&df,double&dp){
       H.h[1]=x[j];H.h[2]=y[j];
       double phi[4];
       dp=H.restore(phi)-r.P;
       for(int k=0;k<4;k++)S[k]=phi[k]/((k&1?-1.:1.)*(G[k<2?1:4]-1.));
       S[4]=thickness1;S[5]=H.b[1];S[6]=thickness2;
       S[7]=r.axis;S[8]=6.25;S[9]=r.f;
       Matrix6 m=train6(S,G[1],G[4]);
       df=fmax(fmax(fabs(m.a-r.M.a),fabs(m.d-r.M.d)),
               fmax(.01*fabs(m.b-r.M.b),100.*fabs(m.c-r.M.c)));
       return df<1.e-8&&fabs(dp)<1.e-10;
   }
};
// The original material pair must recover the archived state on one
// branch. The independent monotone solver must agree at both roots.
DHK void referenceDH(const double*state,const double*g,DHRef*chart,double*results,int*bad){
   int i=blockIdx.x;
   const double*G=g+6*i,*o=state+16*i;
   DHRef&r=chart[i];r.make(o,G);
   DHGeometry h;int n=h.solve(r,o,G,G,0);
   double xx[2],yy[2],v;
   int m=h.eq.bisect(xx,yy,v);double err=0.,near=1.e30;
   if(n!=m||!n){atomicAdd(bad,1);return;}
   for(int j=0;j<n;j++){
       double S[10],a,p,d=0.;
       if(!h.recover(j,r,G,S,a,p))atomicAdd(bad,1);
       for(int k=0;k<4;k++)d=fmax(d,fabs(S[k]-o[k]));
       near=fmin(near,d);
       err=fmax(err,fmax(fabs(xx[j]-h.x[j]),fabs(yy[j]-h.y[j])));
   }
   if(!(near<1.e-9&&err<1.e-9))atomicAdd(bad,1);
   double*q=results+i*8;q[0]=r.Z;q[1]=r.P;q[2]=h.low;q[3]=v;
   q[4]=err;q[5]=near;q[6]=n;q[7]=r.f;
}
DHD bool equalDH(const double*A,const double*B){
   for(int k=0;k<6;k++)if(A[k]!=B[k])return false;
   return true;
}
DHD bool meritDH(double*S,const double*G,const DHRef&r,double&aperture,double&parax,
                  double&fc,int&nr,int&slot){
   Matrix6 F=train6(S,G[0],G[3]),C=train6(S,G[2],G[5]);
   fc=-F.a/F.c+C.a/C.c;
   F.space(r.axis);C.space(r.axis);
   parax=sq6(6.25*(F.a-r.F.a))+sq6(6.25*(C.a-r.C.a))+
         sq6(.0524*(F.b-r.F.b))+sq6(.0524*(C.b-r.C.b));
   slot=S[0]<0.?0:10;
   aperture=screen6sg(S,G,slot,nr);
   aperture+=.04*sq6(fmax(0.,fabs(fc)-.099999));
   return aperture<1.e30&&parax<1.e30&&isfinite(fc);
}
DHK void enumerateDH(int n,int start,int count,int id,const double*cat,const int*use,
               const double*state,const double*base,const DHRef*ref,
               double*cost,int*roots,int*ledger){
    int k=threadIdx.x+blockDim.x*blockIdx.x;
    if(k>=count)return;
    int pair=start+k,i=pair/n,j=pair%n;
    int nt=n*n;
    cost[pair]=cost[nt+pair]=1.e60;
    roots[pair]=roots[nt+pair]=-1;
    if(!use[i]||!use[j])return;
    int b=id/2,fam=id%2;
    const double*G=base+6*b,*A=state+16*b;
    double g[6];for(int a=0;a<3;a++){g[a]=cat[i*3+a];g[3+a]=cat[j*3+a];}
    const DHRef&r=ref[b];
    DHGeometry h;int num=h.solve(r,A,G,g,fam);
    bool anchor=equalDH(g,base)||equalDH(g,base+6);
    int cc[HD_LEDGER]={};
    cc[0]=1;cc[1]=(num>0);cc[2]=(num==2);
    for(int w=0;w<num;w++){
        cc[3]++;
        double S[10],ab,d;
        if(!h.recover(w,r,g,S,ab,d))continue;
        cc[4]++;
        if(anchor){cc[5]++;continue;}
        if(!(S[4]>=2.&&S[6]>=2.))continue;
        cc[6]++;
        double x,y,fc;int slot;
        if(!meritDH(S,g,r,x,y,fc,cc[7],slot))continue;
        cc[8]++;
        cc[9]+=(vd6(g)>vd6(g+3));cc[10]+=(w==1);
        cc[11]+=(fabs(fc)<=.1);
        if(y<cost[pair]){cost[pair]=y;roots[pair]=w;}
        if(x<cost[pair+nt]){cost[pair+nt]=x;roots[pair+nt]=w;}
    }
    cc[12]=roots[pair]>=0;
    cc[13]=cc[12]&&roots[pair]!=roots[pair+nt];
    for(int a=0;a<HD_LEDGER;a++)if(cc[a])atomicAdd(ledger+id*HD_LEDGER+a,cc[a]);
}
DHK void pickDH(int n,int L,int id,int salt,const double*cost,const int*roots,
            const double*cat,const double*state,const double*base,const DHRef*ref,
            double*X,double*G,int*I,int*slot,double*record,int*bad){
   int group=blockIdx.y,t=threadIdx.x,n2=n*n;
   int pos=(2*id+group)*L+blockIdx.x,b=id/2;
   double val=1.e55;int choice=-1;
   for(int block=t;block*L<n2;block+=128){
      int pair=block*L+(blockIdx.x+37*block+salt)%L;
      if(pair>=n2)continue;
      double score=cost[n2*group+pair];
      if(before6(score,pair,val,choice)){val=score;choice=pair;}
   }
   __shared__ double d[128];__shared__ int which[128];
   minimum6(val,choice,d,which);
   if(t)return;
   int a=which[0];
   if(a<0){atomicAdd(bad,1);return;}
   int w=roots[group*n2+a];
   int i=a/n,j=a%n;
   I[2*pos]=i;I[2*pos+1]=j;
   double*g=G+pos*6;
   for(int h=0;h<3;h++){g[h]=cat[i*3+h];g[3+h]=cat[j*3+h];}
   const DHRef&r=ref[b];
   DHGeometry h;int num=h.solve(r,state+16*b,base+6*b,g,id%2);
   double s[10],ab,dp,x,y,fc;int mode,nr=0;
   if(w<0||w>=num||!h.recover(w,r,g,s,ab,dp)||!meritDH(s,g,r,x,y,fc,nr,mode)){
      atomicAdd(bad,1);return;
   }
   double*z=X+9*pos;
   for(int v=0;v<3;v++){z[v]=100.*s[v];z[3+v]=.1*s[4+v];}
   z[6]=10.*(s[7]-r.M.a*r.f);z[7]=.5;z[8]=.99999998;
   slot[pos]=mode;
   double*q=record+pos*10;
   q[0]=x;q[1]=y;q[2]=ab;q[3]=dp;q[4]=fc;q[5]=w;q[6]=num;
   q[7]=vd6(g)>vd6(g+3);q[8]=nr;q[9]=h.low;
}
