// Reduced two-centre estimate. Cross terms between the driving glass
// and each other lens suffice, even though the interpolation is cubic.
struct RHC {
   double d[19],gd[19],l[19],e1,e2,b,c,span,norm;
};
DEV double rhCost(const double*q,const double*y){
    double v=0.;
    for(int i=0;i<19;i++)v=fma(y[i],cd19(q+i*19,y),v);
    return v;
}
DEV double rhP(const RHC&r,const double*x){
    return fmin(1.,fmax(0.,cd19(x,r.l)));
}
DEV double rhDelta(const RHC&r,const double*x,double t){
    return t*(cd19(r.gd,x)+t*(r.b+r.c*t));
}
KERNEL void rhFit(const double*Q,const double*base,const double*target,
                 I axis,const double*held,RHC*rec,double*err){
   if(threadIdx.x)return;
   const double*R=Q+361;RHC&r=*rec;r=RHC{};
   double d[19]={1.},y[19]={1.},e[19]={1.};
   for(int i=1;i<19;i++){
       r.d[i]=d[i]=target[i+23]-base[i+23];
       y[i]=held[i+23]-base[i+23];e[i]=held[i+23]-target[i+23];
   }
   double norm=0.;
   for(int i=1;i<19;i++){
       r.gd[i]=2.*(R[i]-cd19(Q+i*19,d));
       if((i-1)/3==axis){
          for(int j=1;j<19;j++)r.l[i]+=cprior(i,j)*d[j];
          norm+=r.l[i]*d[i];
       }
       r.norm+=cprior(i,i)*d[i]*d[i];
   }
   if(!(norm>1.e-12)){err[0]=-1.;return;}
   for(int i=1;i<19;i++)r.l[i]/=norm;
   r.span=norm;
   r.e1=R[0]-rhCost(Q,d);r.e2=cd19(r.gd,d);
   r.b=3.*r.e1-2.*r.e2;r.c=r.e2-2.*r.e1;
   double f=rhP(r,d),t=rhP(r,y);
   err[0]=norm;err[1]=f;err[2]=Q[0]/625.;err[3]=R[0]/625.;
   err[4]=rhCost(Q,d)/625.;err[5]=rhCost(Q,d)+rhDelta(r,d,f)-R[0];
   err[6]=r.e2+2.*r.b+3.*r.c;
   err[7]=t;err[8]=rhCost(Q,y)/625.;
   err[9]=(rhCost(Q,y)+rhDelta(r,y,t))/625.;err[10]=rhCost(R,e)/625.;
}
DEV double rhPart(const RHC&r,const double*x,int k,double t,double scale,double mu){
   double v[3];int h=3*k+1;
   for(int j=0;j<3;j++)v[j]=x[j]-t*r.d[h+j];
   return scale*t*cd3(r.gd+h,x)+mu*matdist(v);
}
KERNEL void rhModify(const RHC*fit,const double*ids0,const int*ids,const double*base,
         const double*g,I n,I axis,I mask,double scale,double mu,double*table){
   const RHC&r=*fit;int k=blockIdx.x,l=k/6,m=k%6;
   for(int i=threadIdx.x;i<n*n;i+=128){
       int a=ids[l*n+i/n],b=ids[m*n+i%n];
       double v=ids0[k*n*n+i];
       if(l==m&&(mask&(1<<l))&&a==int(base[42+l]))v=1.e50;
       if(l==axis||m==axis){
           int u=l==axis?a:b,p=axis==l?m:l,q=l==axis?b:a;
           double t=0.,x[3];
           for(int j=0;j<3;j++){
              t=fma(r.l[1+3*axis+j],g[3*u+j]-base[24+3*axis+j],t);
              x[j]=g[3*q+j]-base[24+3*p+j];
           }
           t=fmin(1.,fmax(0.,t));
           v+=rhPart(r,x,p,t,scale,mu);
           if(l==m)v+=scale*t*t*(r.b+r.c*t);
       }
       table[k*n*n+i]=v;
   }
}
KERNEL void rhCheck(const double*Q,const RHC*fit,const int*ids,const double*base,const double*g,
            const double*score,double scale,double mu,double*out){
    if(threadIdx.x)return;
    int k=blockIdx.x;ids+=6*k;out+=7*k;
    const RHC&r=*fit;double x[19]={1.},w[19]={1.},d[18];int count=0;
    for(int i=0;i<6;i++){
        for(int j=0;j<3;j++)x[3*i+j+1]=g[3*ids[i]+j]-base[24+3*i+j];
        count+=ids[i]!=int(base[42+i]);
    }
    double t=rhP(r,x),pen=0.;
    for(int j=0;j<18;j++){
        d[j]=x[j+1]-t*r.d[j+1];w[j+1]=x[j+1]-r.d[j+1];
    }
    for(int j=0;j<6;j++)pen+=matdist(d+3*j);
    double m=rhCost(Q,x),v=rhDelta(r,x,t);
    out[0]=m/625.;out[1]=(m+v)/625.;out[2]=rhCost(Q+361,w)/625.;
    out[3]=t;out[4]=pen;out[5]=fabs(m+scale*v+mu*pen-score[k]);out[6]=count;
}
