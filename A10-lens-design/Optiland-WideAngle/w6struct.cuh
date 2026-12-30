// Real-ray continuation through an exchange of the limiting clear radius
// and the end of the E4/E5 gap which sets minimum clearance.
// The optical layout itself is always E3/E4 cemented at the stop.
// Extra columns are inactive in all endpoint comparisons.
constexpr int S6N=9, S6D=24;
static_assert(NR==8*(3*NQ+1)+S6N,"structural residual stride");
static_assert(sizeof(Env)==(51+12)*sizeof(double),"structural envelope stride");

struct S6Term { double goal,scale,offset,weight; };
struct S6Plan { S6Term terms[S6N]; };
struct S6Obs { double z[S6D]; };
static_assert(sizeof(S6Plan)==S6N*4*sizeof(double),"plan");
static_assert(sizeof(S6Obs)==S6D*sizeof(double),"obs");

// At + and - unit pupil coordinates, use the true launch coordinates and
// transmitted momenta. ell3 is the final, converged ray's glass length.
// Optical depth is for intensity. Averaging opposing edge depths cancels
// an affine tilt, and subtracting the chief cancels uniform attenuation.
DEV bool S6observe(const Lens&v,const Env&e,const Ref*r,S6Obs&obs){
   double*h=obs.z;
   for(int j=0;j<S6D;j++)h[j]=0.;
   if(e.bad)return false;
   double a=sqrt(e.h[4]),b=sqrt(e.h[7]),s=sqrt(e.h[6]);
   double r34=fmax(fmax(a,b),s),r5=sqrt(fmax(e.h[8],e.h[9]));
   double R=fmin(r34,r5)*1.000010+.000120;
   h[0]=b-fmax(a,s);
   h[1]=sag(v.a[7],R)-sag(v.a[8],R);
   for(int w=0;w<3;w++){
      int j=9+w;
      if(!(r[j].wy<0.&&r[j].wx<0.&&r[j-3].wy<0.&&e.edge[w][0]>0.))return false;
      h[2]+=log(-r[j].wy)/3.;
      h[3]+=log(e.edge[w][0])/3.;
      h[4]+=e.edge[w][1]/3.;
      h[5]+=log(-r[j-3].wy)/3.;
      h[6]+=log(-r[j].wx)/3.;
      h[7]+=e.edge[w][2]/3.;
      h[21+w]=e.edge[w][3];
   }
   h[8]=(1.-v.n[7])*v.a[4]; // strength of E3's negative entrance power
   h[9]=a;h[10]=s;h[11]=b;
   h[12]=v.a[23];h[13]=v.a[23]-h[1];
   h[14]=v.a[5];h[15]=v.a[32];h[16]=v.a[35];
   h[17]=v.a[5]*(r34*1.000010+.000120);
   double p=(1.-v.n[10])*v.a[7],q=(v.n[13]-1.)*v.a[8];
   h[18]=p+q-v.a[23]*p*q;
   h[19]=v.a[7];h[20]=v.a[8];
   for(int j=0;j<S6D;j++)if(!isfinite(h[j]))return false;
   return true;
}

// Every prescription is evaluated by the same spectral OTF code. All
// additions below are identifiable as auxiliary squared residuals.
// counts: models, rays attempted, actual aiming passes, bad, proxy feasible.
KERNEL void S6merit(const Lens*L,const Env*env,const Ref*refs,
                    const S6Plan*plans,int stride,double*res,Quality*quality,
                    S6Obs*obs,double*counts){
   int i=blockIdx.x,b=i/stride;
   auto &q=quality[i];
   bool ok=S6observe(L[i],env[i],refs+i*12,obs[i]);
   if(!ok){q.bad=fmax(q.bad,1.);q.v=1.e3;obs[i]={};}
   double extra=0.;
   for(int j=0;j<S6N;j++){
      const S6Term&t=plans[b].terms[j];
      double r=0.;
      if(ok&&t.weight>0.)
         r=t.weight*fmax(0.,(t.goal-obs[i].z[j])/t.scale+t.offset);
      res[(i+1)*NR-S6N+j]=r;
      extra+=sq(r);
   }
   if(ok)q.v+=extra;
   double*tot=counts+5*b;
   atomicAdd(tot,1.);atomicAdd(tot+1,double(Ntrace));atomicAdd(tot+2,q.reps);
   if(q.bad)atomicAdd(tot+3,1.);
   if(feasible(q))atomicAdd(tot+4,1.);
}

// The positive directions increase the E4 exit footprint relative to E3,
// thin the outer part of the E4/5 air space, and redistribute power.
// The reference state is measured afresh on the current GPU grid.
// branch: 0 cap only, 1 gap only, 2 both, 3 deeper exchange, 4 E3 power.
// arm: 0 plain continuation, 1 mechanical exchange, 2 with pupil transport.
KERNEL void S6target(const S6Obs*base,const int*route,int arm,
                     int phase,int phases,double amplitude,S6Plan*out){
   int b=blockIdx.x,j=threadIdx.x;
   if(j>=S6N)return;
   const int k=route[b];
   double q=base[b].z[j];
   const double scales[]={.32,.25,.026,.025,.035,.022,.022,.035,.012};
   const double strength[]={1.,.84,.91,.52,.58,.32,.32,.37,.84};
   bool on=true;
   double goal=q;
   switch(j){
     case 0:on=k!=1;goal=k==3?.48:k==4?.15:.10;break;
     case 1:on=k!=0;goal=k==3?.60:k==4?.32:.115;break;
     case 2:goal+=log1p(k==3?.058:.028);break;
     case 3:goal+=log1p(k==3?.038:.014);break;
     case 4:goal+=(k==4?.056:.024);break;
     case 5:goal+=log1p(.005);break;
     case 6:goal+=log1p(.003);break;
     case 7:goal+=.012;break;
     case 8:on=k==4;goal=.012;break;
   }
   if(arm==0 || (arm==1&&j>=2&&j<8))on=false;
   double t=fmin(1.,double(phase)/double(phases-1));
   bool handoff=(phase==phases);
   double weight=on?amplitude*strength[j]:0.;
   if(handoff&&(j<2||j==8))weight*=.28;
   auto &u=out[b].terms[j];
   // Never push backward if a different seed already satisfies a target.
   u={q+t*fmax(0.,goal-q),scales[j],phase==1?0.:u.offset,weight};
}

// A bounded unilateral multiplier offsets the next stage's hinge. It is
// a continuation aid only, never a test of physical feasibility.
KERNEL void S6update(S6Plan*plans,const S6Obs*obs,const Quality*q){
   int b=blockIdx.x,j=threadIdx.x;
   if(j>=S6N)return;
   auto &u=plans[b].terms[j];
   if(!q[b].bad&&u.weight>0.)
       u.offset=fmin(1.25,fmax(0.,u.offset+(u.goal-obs[b].z[j])/u.scale));
}

KERNEL void S6prefer(Lens*state,const Lens*best,const Quality*q){
   int b=blockIdx.x;
   if(feasible(q[b]))state[b]=best[b];
}

// Verify input material rows on device before reusing a stored design.
// Rebuild the exact catalogue arrays to exclude hidden continuous states.
KERNEL void S6check(Lens*raw,const double*table,const int*ids,int*bad){
   int b=blockIdx.x;auto &x=raw[b];
   if(!(fabs(x.a[5]-x.a[6])<1.e-12&&fabs(x.a[21])<1.e-12))bad[b]=1;
   for(int i=0;i<8;i++){
      auto v=table+6*ids[b*8+i];
      for(int w=0;w<3;w++){
         if(!(v[w]>1.&&v[3+w]>=0.&&fabs(x.n[3*i+w]-v[w])<2.e-12&&
              fabs(x.al[3*i+w]-v[3+w])<2.e-12))bad[b]=1;
         x.n[3*i+w]=v[w];x.al[3*i+w]=v[3+w];
      }
   }
}

// Paired directional check for the new columns, including the chain
// through true implicit aiming. Report full and half central differences.
KERNEL void S6vary(const Lens*source,Lens*probe,double eps){
    int b=blockIdx.x,k=threadIdx.x;
    if(k>=4)return;
    Lens x=source[b];double z[NZ];encode(x,z);
    double t=(k&1?-1.:1.)*(k>=2?.5:1.)*eps;
    z[1]+=.21*t;z[4]-=.71*t;z[5]-=.33*t;z[6]+=.7*t;
    z[7]-=.23*t;z[18]+=.3*t;z[19]-=.17*t;z[20]+=.21*t;
    chart(x,z);probe[b*4+k]=x;
}

KERNEL void S6diff(const S6Obs*v,const Quality*q,double eps,double*report){
   int b=blockIdx.x,j=threadIdx.x;
   if(j>=S6N)return;
   int k=4*b;
   const auto &a=v[k],&c=v[k+1],&d=v[k+2],&e=v[k+3];
   double u=(a.z[j]-c.z[j])/(2.*eps),w=(d.z[j]-e.z[j])/eps;
   auto out=report+(b*S6N+j)*4;
   out[0]=u;out[1]=w;out[2]=fabs(u-w);
   out[3]=q[k].bad+q[k+1].bad+q[k+2].bad+q[k+3].bad;
}
