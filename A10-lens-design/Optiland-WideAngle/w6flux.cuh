// Fixed-ray optical path lengths separate the eight absorbers. The log
// amplitude is affine in the 24 intensity attenuation coefficients. No
// fractional change to a coefficient is ever a physical catalogue result.
constexpr int NFJ=5*NQ;
struct FTerm { double x,y,length[8]; };
KERNEL void flengths(const Lens*L,const double2*xy,double*ell,double*check,int*bad){
  int j=blockIdx.x,i=threadIdx.x,w=j%3;
  if(i>=NP)return;
  Hit h;double t;int reps=0;
  bool good=shoot(L[0],w,10.*(j/3),xy[i].x,xy[i].y,h,nullptr,t,reps);
  if(!good){atomicAdd(bad,1);return;}
  double e=0.;
  for(int k=0;k<8;k++){
     double m=h.distance[k];
     if(!(m>0.))atomicAdd(bad,1);
     ell[(j*NP+i)*8+k]=m;
     e=fma(.5*L->al[3*k+w],m,e);
  }
  check[j*NP+i]=fabs(e+h.logA);
}
// Store the unperturbed mass of each overlap term or normaliser and
// its log intensity directional derivatives. All primes below refer
// only to extinction, with ray paths and refractive indices unchanged.
KERNEL void fterms(const double*ell,const double2*op,const double*mass,
                    const double2*wave,const double2*pair,const double*E,
                    const Ref*ref,FTerm*T){
   int j=blockIdx.y,t=threadIdx.x,v=blockIdx.x;
   if(t>=NQ)return;
   int axis=(v-1)>>1;int idx=0;
   FTerm&a=T[(5*j+v)*NQ+t];
   if(v){
      const Ref&r=ref[j];double w=axis?r.wx:r.wy;
      int lag=int(20.*r.wl*(Npix-1.)/fabs(w));
      idx=2*(lag+((v-1)&1))+axis;
      int s=(j/3)*6+axis*3+(j%3);
      double2 v1=pair[(s*2+((v-1)&1))*NQ+t];
      double c,z;sincos(v1.y,&z,&c);
      a.x=v1.x*c;a.y=v1.x*z;
   }else{
      double x=0.;
      for(int u=0;u<NP;u++)x=fma(wave[j*NP+u].x,op[u*NQ+t].x,x);
      a.x=mass[t]*exp(x);a.y=0.;
   }
   for(int k=0;k<8;k++){
      double y=0.;
      for(int u=0;u<NP;u++)y=fma(ell[(j*NP+u)*8+k],op[(idx*NP+u)*NQ+t].x,y);
      a.length[k]=.5*y;
   }
}
// One calculation per candidate, field and colour. Like the original
// MTF judge the colours are normalised separately before summing.
KERNEL void fscore(const FTerm*terms,const double*E0,const double*delta,double*out){
   int j=blockIdx.y,w=j%3,b=blockIdx.x,t=threadIdx.x;
   delta+=24*b;
   double *r=out+(12*b+j)*5;
   double e=0.,rt=0.,it=0.,rs=0.,is=0.;
   for(int u=t;u<NFJ;u+=blockDim.x){
       const FTerm&x=terms[j*NFJ+u];
       double z=0.;for(int k=0;k<8;k++)z=fma(delta[k*3+w],x.length[k],z);
       double a=exp(-z);
       if(u<NQ)e+=x.x*a;
       else if(u<3*NQ){rt+=x.x*a;it+=x.y*a;}
       else{rs+=x.x*a;is+=x.y*a;}
   }
   e=sumblock(e);rt=sumblock(rt);it=sumblock(it);rs=sumblock(rs);is=sumblock(is);
   if(!t){
      double k=E0[j]/e;
      r[0]=e;r[1]=k*rt;r[2]=k*it;r[3]=k*rs;r[4]=k*is;
   }
}
KERNEL void fagg(const double*o,const Quality*base,double*out,int n){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=n)return;
    o+=b*60;
    double s=0.,flux=1.,mtf=1.;
    for(int j=0;j<4;j++)for(int a=0;a<2;a++){
       double x=0.,y=0.;
       for(int w=0;w<3;w++){
          const double*v=o+5*(j*3+w);flux=fmin(flux,v[0]);x+=v[2*a+1];y+=v[2*a+2];
       }
       double m=a?x:hypot(x,y);
       s+=.125*sq(1.-m);mtf=fmin(m,mtf);
    }
    if(!(flux>1.e-18&&isfinite(s)&&mtf>0.))s=1.e4;
    out[4*b]=s;out[4*b+1]=flux;out[4*b+2]=s-base->v;out[4*b+3]=mtf;
}


// Write optical counterfactuals, paired central differences and a
// catalogue of single-element absorption substitutions.
KERNEL void fdelta(const Lens*L,const Glass*cat,int n,double h,
                   int count,int off,double*d){
    int i=blockIdx.x,t=threadIdx.x,b=i+off;
    if(i>=count||t>=24)return;
    int k=t/3,w=t%3;
    double val=0.;
    if(b>=1&&b<=48)val=(b-1)/2==t?(b%2?h:-h):0.;
    else if(b>=49){
       int j=(b-49)/n,a=(b-49)%n;
       if(j==k)val=cat[a].a[w]-L->al[t];
    }
    d[24*i+t]=val;
}
KERNEL void fderiv(const double*out,double h,double*derivs){
   int t=threadIdx.x;
   if(t>=24)return;
   const double*a=out+4*(1+2*t),*b=a+4;
   derivs[t*3]=(a[0]-b[0])/(2.*h);
   derivs[t*3+1]=(a[2]+b[2])/(h*h);
   derivs[t*3+2]=(a[1]-b[1])/(2.*h);
}
KERNEL void fselect(const Lens*L,const Glass*cat,int n,const int*ok,
                   const double*value,int nkeep,double*records,int*order){
   int k=blockIdx.x,t=threadIdx.x,arm=blockIdx.y;
   extern __shared__ double scores[];
   const Glass prior=material(*L,k);
   value+=4*(49+n*k);
   int base=(k*4+arm)*nkeep;
   for(int j=t;j<n;j+=blockDim.x){
      const Glass v=cat[j];
      double dn=0.,diff=0.,high=0.;
      for(int w=0;w<3;w++){
          dn=fmax(dn,fabs(v.n[w]-prior.n[w]));
          diff=fmax(diff,fabs(v.a[w]-prior.a[w]));
          high=fmax(high,v.a[w]);
      }
      bool eligible=ok[j]&&diff>1.e-13;
      if(arm==0)eligible&=dn<=1.e-10;
      if(arm==1)eligible&=dn<=.015;
      if(arm==2)eligible&=dn<=.085;
      scores[j]=eligible?value[4*j]:1.e80;
   }
   __syncthreads();
   for(int i=0;i<nkeep;i++){
      double v=1.e60;int m=-1;
      for(int j=t;j<n;j+=blockDim.x)if(scores[j]<v){v=scores[j];m=j;}
      bestwarp(v,m);
      if(!t){
         order[base+i]=m;
         if(m>=0){
           scores[m]=1.e80;
           double*row=records+10*(base+i);
           for(int j=0;j<4;j++)row[j]=value[4*m+j];
           const Glass x=cat[m];
           for(int w=0;w<3;w++){row[w+4]=x.n[w]-prior.n[w];row[w+7]=x.a[w]-prior.a[w];}
         }
      }
      __syncthreads();
   }
}
KERNEL void fdirect(const Lens*l,const Glass*cat,const int*order,int keep,Lens*out){
   int b=blockIdx.x,t=threadIdx.x;
   if(t)return;
   int i=b/4,m=order[b*keep];
   out[b]=l[0];
   if(m<0)return;
   for(int w=0;w<3;w++)out[b].al[i*3+w]=cat[m].a[w];
}
KERNEL void ferrors(const Quality*test,const int*order,int keep,const double*score,int n,double*err){
    int t=threadIdx.x,b=t/4,m=order[t*keep];
    if(m<0){err[t]=0.;return;}
    const double*row=score+4*(49+n*b+m);
    err[t]=fmax(fabs(row[0]-test[t].v),fabs(row[1]-test[t].flux));
}

