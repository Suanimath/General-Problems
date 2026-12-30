
// Transport derivatives in d-line powers and reduced thicknesses.
// Each destination is a real five-record tuple and is held fixed here.
KERNEL void dfWarp(const Lens*base,const Lens*now,const double*J0,const double*G0,double*J,double*G){
   int k=blockIdx.x,b=blockIdx.y,t=threadIdx.x;
   bool cur=k<14;
   int s=cur?k+(k>=6):k-14+(k-14>=5);
   double a=base[0].n[3*(s/2)+1],c=now[b].n[3*(s/2)+1],
        scale=cur?(s==5?1.:(c-1.)/(a-1.)):(s&1?1.:a/c);
   for(int j=t;j<NR;j+=blockDim.x)J[(b*NZ+k)*NR+j]=scale*J0[k*NR+j];
   if(t<NC)G[(b*NC+t)*NZ+k]=scale*G0[t*NZ+k];
}
KERNEL void dfPack(const Quality*Q,const double*C,Quality*padQ,double*padC,int*fail){
   int b=blockIdx.x,t=threadIdx.x;
   if(t<NC)padC[b*NS*NC+t]=C[b*NC+t];
   if(!t){padQ[b*NS]=Q[b];fail[b]=Q[b].bad!=0.;}
}
KERNEL void dfNormal(const double*res,const double*J,double*H){
  int i=blockIdx.x,j=blockIdx.y,b=blockIdx.z,t=threadIdx.x;
  if(j<i)return;
  const double*x=J+(b*NZ+i)*NR;
  const double*y=j==NZ?res+b*NR:J+(b*NZ+j)*NR;
  double h=0.;
  for(int k=t;k<NR;k+=blockDim.x)h=fma(x[k],y[k],h);
  double z=sumblock(h);
  if(t==0){
    H[b*NH+j*NZ+i]=(j==NZ?-z:z);
    if(i!=j&&j!=NZ)H[b*NH+i*NZ+j]=z;
  }
}
// Geometry-only rank-one secant correction. No false derivative updates
// across changes of material, and no update if either ray bundle was lost.
KERNEL void dfSecant(const Lens*last,const Lens*now,const double*x,const double*y,
        const double*c,const double*d,const Quality*p,const Quality*q,double beta,double*J,double*G){
   int t=threadIdx.x,b=blockIdx.y,i=t+blockIdx.x*blockDim.x;
   if(p[b].bad||q[b].bad)return;
   __shared__ double h[NZ],f;
   if(!t){
       double z[NZ],u[NZ],s=0.;
       encode(last[b],z);encode(now[b],u);
       for(int j=0;j<NZ;j++){h[j]=u[j]-z[j];s+=h[j]*h[j];}
       f=s>1.e-18?beta/s:0.;
   }
   __syncthreads();
   if(i>=NR+NC||f==0.)return;
   int k=i<NR?b*NR+i:b*NC+i-NR;
   double val=i<NR?y[k]-x[k]:d[k]-c[k];
   double*v=i<NR?J+b*NZ*NR+i:G+k*NZ;
   int step=i<NR?NR:1;
   for(int j=0;j<NZ;j++)val=fma(-h[j],v[step*j],val);
   for(int j=0;j<NZ;j++)v[step*j]=fma(f*val,h[j],v[step*j]);
}
KERNEL void dfRecord(const Quality*Q,const double*C,const Quality*bestq,const Lens*best,
        Lens*state,const double*orig,double*ranking,double*info){
   int b=blockIdx.x;
   auto&q=Q[b];
   auto&z=bestq[b];
   double neg=0.,m=0.;
   for(int j=0;j<NC;j++){double v=fmin(C[b*NC+j],0.);neg+=v*v;m-=v;}
   bool ok=!q.bad&&q.walk>0.&&isfinite(q.v+neg);
   bool won=feasible(z)&&(!ok||z.v<=q.v+.0002*m+.02*neg);
   double price=won?z.v:ok?q.v+.0002*m+.02*neg:1.e3;
   if(won)state[b]=best[b];
   const double*row=orig+b*NREC;
   double*w=ranking+b*NREC,*out=info+b*8;
   for(int i=0;i<NREC;i++)w[i]=row[i];
   w[4]=price; w[15]=price<1.&&isfinite(price);
   out[0]=row[4];out[1]=q.v;out[2]=q.slack;out[3]=m;out[4]=z.v;
   out[5]=price;out[6]=won;out[7]=q.bad;
}


KERNEL void dfPick(const double*vals,Pick*p,int*where){
   int k=blockIdx.x;
   if(!threadIdx.x){where[k]=k;p[k]=Pick{vals[k],k,0};}
}

