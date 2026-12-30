// Pulled-back optical Lagrangian. The GN sensitivity is used as a
// direction field, not claimed to be the derivative of the exact minimizer.
// All coordinates include the real d-index power/thickness reparameterization.
constexpr int CQ=127,CY=16;
DEV double unit6(int i){return i%6==0?1.:i%6<3?.5:.01;}
DEV void trinum(int a,int&i,int&j){
  i=0;while(a>i){a-=i+1;i++;}j=a;
}
KERNEL void scales6(const double*X,double step,double*h){
    int i=threadIdx.x;
    if(i>=MP)return;
    double y=1./sq(unit6(i));
    for(int k=0;k<NZ;k++)y+=sq(X[(i+1)*NZ+k]);
    h[i]=step/sqrt(y);
}
DEV void coordshift6(Lens&L,int i,int j,double di,double dj,const double *X){
    for(int p=0;p<NA;p++)if(p==i/6||p==j/6){
      int k=slot(p);double q[6];
      coords(material(L,k),q);
      if(p==i/6)q[i%6]+=di;
      if(p==j/6)q[j%6]+=dj;
      subst(L,k,raw(q));
    }
    double z[NZ];encode(L,z);
    for(int k=0;k<NZ;k++)z[k]+=X[(1+i)*NZ+k]*di+X[(1+j)*NZ+k]*dj;
    chart(L,z);
}
KERNEL void offsets6(int p,int count,const Lens*old,const double*X,const double*delta,Lens*batch){
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=count)return;
    int k=t+p,i,j;trinum(k/8,i,j);
    double a=(k&4)?.5:1.;
    Lens L=*old;
    coordshift6(L,i,j,delta[i]*(k&1?-a:a),delta[j]*(k&2?-a:a),X);
    batch[t]=L;
}
// F(d) = <r(0), r(d)-r(0)> - mu^T (c(d)-c(0)).
// Hess(F) enters the quadratic matrix of S with coefficient 1.
// Subtracting the linear model twice is unnecessary in a centered stencil.
DEV double cs6(double v){
    __shared__ double a[128];int t=threadIdx.x;
    a[t]=v;__syncthreads();
    for(int d=64;d;d>>=1){
       if(t<d)a[t]+=a[t+d];
       __syncthreads();
    }
    return a[0];
}
KERNEL void collapse6(int nr,const double*r0,const double*c0,const double*mu,
           const double*r,const double*c,const double*y,double*out,int*bad){
    int b=blockIdx.x,t=threadIdx.x;
    double v=0.;
    for(int k=t;k<nr;k+=blockDim.x)v=fma(r0[k],r[b*nr+k]-r0[k],v);
    if(t<CQ)v=fma(-mu[t],c[b*CQ+t]-c0[t],v);
    double f=cs6(v);
    if(!t){out[b]=f;bad[b]=y[b*CY+11]!=0.||!isfinite(f);}
}
KERNEL void curve_matrix6(const double *Q,const double*h,const double*values,const int*bad,
               double kappa,double eps,double*M,double*diagnostic){
    int b=blockIdx.x,i,j;trinum(b,i,j);
    double r[2]={};bool missing=false;
    for(int p=0;p<2;p++){
      int u=8*b+4*p;
      for(int n=0;n<4;n++)missing|=bad[u+n]!=0;
      r[p]=((values[u]-values[u+1])-(values[u+2]-values[u+3]))/
                     ((p?1.:4.)*h[i]*h[j]);
    }
    int x=(i+1)*MS+j+1,z=(j+1)*MS+i+1;
    double scale=sqrt(fabs(Q[(i+1)*(MS+1)]*Q[(j+1)*(MS+1)]));
    double change=fabs(r[1]-r[0]);
    bool ok=!missing&&change<=eps*fmax(1.e-13,scale+fabs(r[1]));
    double update=ok?kappa*((4.*r[1]-r[0])/3.):0.;
    M[x]=M[z]=Q[x]+update;
    double*d=diagnostic+6*b;
    d[0]=Q[x];d[1]=missing?0.:r[0];d[2]=missing?0.:r[1];
    d[3]=update;d[4]=ok;d[5]=missing;
}
KERNEL void curve_review6(const double*diag,int count,double*out){
    double fine=0.,correction=0.,diff=0.,ref=0.,rejected=0.,bad=0.;
    for(int i=0;i<count;i++){
        const double*d=diag+6*i;
        ref+=sq(d[0]);fine+=sq(d[2]);diff+=sq(d[2]-d[1]);correction+=sq(d[3]);
        bad+=d[5];rejected+=1.-d[4];
    }
    out[0]=sqrt(ref);out[1]=sqrt(fine);out[2]=sqrt(diff);
    out[3]=sqrt(correction);out[4]=rejected;out[5]=bad;
}
struct Entry6 {double d[6],d2,val,xd[NZ];};
KERNEL void entries6(const Lens*L,const Glass*cat,int n,const int*ok,
           const double*Q,const double*X,Entry6*tab){
    int p=blockIdx.y,t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>=n)return;
    double q[6],d[6];
    int k=slot(p);coords(material(*L,k),q);coords(cat[t],d);
    Entry6&e=tab[p*n+t];
    double norm=0.,v=0.;
    for(int i=0;i<6;i++){
       d[i]-=q[i];norm+=sq(d[i]/unit6(i));e.d[i]=d[i];
    }
    if(!ok[t]||norm<1.e-15){e.d2=1.e40;return;}
    e.d2=norm;
    for(int a=0;a<6;a++){
       int row=1+6*p+a;
       double u=2.*Q[row];
       for(int j=0;j<6;j++)u=fma(Q[row*MS+1+6*p+j],d[j],u);
       v=fma(d[a],u,v);
    }
    e.val=v;
    for(int z=0;z<NZ;z++){
       double y=0.;
       for(int i=0;i<6;i++)y=fma(d[i],X[(6*p+1+i)*NZ+z],y);
       e.xd[z]=y;
    }
}
struct Curve6Pick{double merit;int p,q;};
DEV void min6(double&v,int&id){
    __shared__ double W[128];__shared__ int I[128];
    int t=threadIdx.x;
    W[t]=v;I[t]=id;__syncthreads();
    for(int r=64;r;r>>=1){
        if(t<r&&(W[t+r]<W[t]||(W[t+r]==W[t]&&I[t+r]<I[t]))){
            W[t]=W[t+r];I[t]=I[t+r];
        }
        __syncthreads();
    }
    v=W[0];id=I[0];__syncthreads();
}
// Spectral trust regions. A material is charged for its actual contrast
// to the anchor, and a two-material proposal must change both positions.
KERNEL void enumerate6(int n,const Entry6*tab,const double*Q,double limit,
     double extra,Curve6Pick*pool,unsigned long long*count){
    int p,q,a=blockIdx.x,t=threadIdx.x,b=blockIdx.y;trinum(b,p,q);
    const Entry6&e=tab[p*n+a];
    double best[3]={1.e50,1.e50,1.e50};int id[3]={-1,-1,-1},ct[3]={};
    double z[6]={};
    if(e.d2<limit*limit){
       for(int k=0;k<6;k++)for(int j=0;j<6;j++)
           z[k]=fma(2.*Q[(1+6*p+j)*MS+1+6*q+k],e.d[j],z[k]);
       for(int i=t;i<(p==q?1:n);i+=128){
          const Entry6&f=tab[q*n+i];
          double d=e.d2+(p==q?0.:f.d2);
          if(d>=limit*limit)continue;
          int ring=d<sq(.16*limit)?0:d<sq(.48*limit)?1:2;
          double val=Q[0]+e.val;
          if(p!=q){
             val+=f.val;
             for(int k=0;k<6;k++)val=fma(z[k],f.d[k],val);
          }
          double price=extra*d*d;
          val+=price;
          ct[ring]++;
          if(val<best[ring]){best[ring]=val;id[ring]=p==q?a:i;}
       }
    }
    for(int j=0;j<3;j++){
       min6(best[j],id[j]);double m=cs6(ct[j]);
       if(!t){
           pool[(3*b+j)*n+a]={best[j],a,id[j]};
           if(m>0.)atomicAdd(count+3*b+j,(unsigned long long)m);
       }
       __syncthreads();
    }
}
KERNEL void curve_top6(int n,const Curve6Pick*pool,int*ab,double*val){
    int b=blockIdx.x,t=threadIdx.x,loc=-1;double v=1.e48;
    for(int j=t;j<n;j+=128){
       const Curve6Pick&c=pool[b*n+j];
       if(c.merit<v){v=c.merit;loc=j;}
    }
    min6(v,loc);
    if(!t){
       int i,j;trinum(b/3,i,j);
       ab[4*b]=i;ab[4*b+1]=j;
       ab[4*b+2]=loc>=0?pool[b*n+loc].p:-1;
       ab[4*b+3]=loc>=0?pool[b*n+loc].q:-1;
       val[b]=v;
    }
}

constexpr int CL=18;
DEV void curvedir(const int*ab,const Entry6*tab,int n,double*d,double*z){
    int i=ab[0],j=ab[1];
    const Entry6&a=tab[n*i+ab[2]],&b=tab[n*j+ab[3]];
    for(int k=0;k<MS;k++)d[k]=0.;
    for(int k=0;k<6;k++){d[1+6*i+k]=a.d[k];d[1+6*j+k]=b.d[k];}
    for(int k=0;k<NZ;k++)z[k]=a.xd[k]+(i==j?0.:b.xd[k]);
}
KERNEL void curve_lens6(const Lens*anchor,int n,const Entry6*tab,const int*ab,
             const Glass*cat,Lens*out,double *step){
   int t=threadIdx.x,b=blockIdx.x;
   ab+=4*b;
   Lens&lens=out[3*b+t];lens=*anchor;
   if(ab[2]<0){if(!t)step[b]=0.;return;}
   double d[MS],z[NZ];curvedir(ab,tab,n,d,z);
   double v=1.e-19;
   for(int i=0;i<NZ;i++)v+=sq(z[i]);
   for(int i=1;i<MS;i++)v+=sq(d[i]/unit6(i-1));
   double h=fmin(.05,.0006/sqrt(v));
   if(!t)step[b]=h;
   double a=t==2?1.:t?-h:h;
   for(int pos=0;pos<(ab[0]==ab[1]?1:2);pos++){
      int j=ab[pos],k=slot(j);
      Glass g=cat[ab[pos+2]];
      if(t!=2){
         double u[6];coords(material(lens,k),u);
         for(int i=0;i<6;i++)u[i]+=a*d[1+6*j+i];
         g=raw(u);
      }
      subst(lens,k,g);
   }
   double x[NZ];encode(lens,x);
   for(int i=0;i<NZ;i++)x[i]+=a*z[i];
   chart(lens,x);
}
// A dispersion direction not used for differentiating the chart provides
// an out-of-stencil check. Report the measured second derivative alongside
// both models with the same regularizers. No manufacturing label here.
KERNEL void curve_diag6(int n,const Entry6*tab,const int*ab,const double*h,const double*Q0,
        const double*Q1,const double*c0,const double*y0,const double*mu,
        const double*c,const double*y,const double*C,const double*Am,
        double eta,double price,double fee,double*log){
    int b=blockIdx.x;double*l=log+b*CL;
    ab+=4*b;
    for(int k=0;k<CL;k++)l[k]=0.;
    if(ab[2]<0){l[0]=l[1]=1.e10;return;}
    double d[MS],z[NZ];curvedir(ab,tab,n,d,z);
    double scale=0.,xd=0.,lin=0.,gn=0.,lag=0.;
    for(int i=1;i<MS;i++){
       scale+=sq(d[i]/unit6(i-1));
       lin+=2.*Q0[i]*d[i];
       for(int j=1;j<MS;j++){
          gn+=d[i]*d[j]*Q0[i*MS+j];
          lag+=d[i]*d[j]*Q1[i*MS+j];
       }
    }
    for(int i=0;i<NZ;i++)xd+=sq(z[i]);
    double slack=1.e10,low=1.e10;
    for(int k=0;k<CQ;k++){
       double fl=C[k],fm=Am[k];
       for(int i=1;i<MS;i++){fl+=d[i]*C[CQ*i+k];fm+=d[i]*Am[CQ*i+k];}
       slack=fmin(slack,fl);if(mu[k]>1.e-10)low=fmin(low,fm);
    }
    double actual=0.,slope=0.;
    bool ok=true;
    for(int i=0;i<2;i++){
       int k=3*b+i;
       double dl=y[k*CY+8]-y0[8];
       if(y[k*CY+11]!=0.)ok=false;
       for(int j=0;j<CQ;j++)dl-=2.*mu[j]*(c[k*CQ+j]-c0[j]);
       actual+=.5*dl;slope+=(i?-.5:.5)*dl;
    }
    ok=ok&&isfinite(actual)&&isfinite(slope);
    double F=h[b];
    actual=ok?actual/(F*F)+eta*xd+price*scale:0.;
    slope=ok?slope/F:0.;
    int k=3*b+2;
    l[0]=Q0[0]+lin+gn;l[1]=Q1[0]+lin+lag;
    l[2]=scale;l[3]=fee*sq(scale);l[4]=sqrt(xd);l[5]=slack;l[6]=low;
    l[7]=lin;l[8]=slope;l[9]=gn;l[10]=lag;l[11]=actual;l[12]=F;l[13]=ok;
    l[14]=y[k*CY+8];l[15]=y[k*CY+10];l[16]=y[k*CY+11];l[17]=y[k*CY+9];
}
// Within each screen, keep the best per distinct pair first, then fill
// by increasing merit. Sorting is performed only on the device.
KERNEL void curve_order6(int n,const double*raw,const int*ab,int*k){
    int used[45]={},pairs[15]={};
    for(int i=0;i<n;i++){
       double best=1.e35;int p=-1;
       for(int j=0;j<n;j++)if(!used[j]&&ab[4*j+2]>=0){
           double v=raw[j]+(pairs[j/3]?1.:0.);
           if(v<best){best=v;p=j;}
       }
       k[i]=p;
       if(p>=0){used[p]=1;pairs[p/3]=1;}
    }
}
