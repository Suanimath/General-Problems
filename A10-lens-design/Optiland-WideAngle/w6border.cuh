// Do not heat the geometry by independently ranking one glass at a time.
// At each ordered slot pair, explicitly evaluate all distinct joint spectra.
// wa... methods compare 2*J'J and the full dense-optics Lagrangian curvature.
constexpr int WAB=6,WAM=48,WAS=2,WAP=36,WAH=16;
struct WAFeat {
  double d[6],r[WAM],dz[NZ],net[NZ],linear,quadratic,span,valid;
};
static_assert(sizeof(WAFeat)==116*sizeof(double),"wa stride");
DEV double waDot(const double*a,const double*b){
   double v=0.;for(int k=0;k<6;k++)v=fma(a[k],b[k],v);return v;
}
DEV void waSlots(int p,int&i,int&j){
   i=0;while(p>=i+1)p-=++i;j=p;
}
DEV double waNorm(int j){return j<14?1.:.25;}
DEV bool waSame(const Glass&g,const Glass&h){
   for(int k=0;k<3;k++)if(fabs(g.n[k]-h.n[k])>2.e-14||fabs(g.a[k]-h.a[k])>2.e-14)return false;
   return true;
}
KERNEL void waUnique(const Glass*cat,int n,int*use,int*count){
   int i=threadIdx.x+blockIdx.x*blockDim.x;if(i>=n)return;
   Glass h=cat[i];bool ok=true;
   for(int k=0;k<3;k++)ok&=h.n[k]>1.&&h.a[k]>=0.&&isfinite(h.n[k]+h.a[k]);
   for(int j=0;ok&&j<i;j++)if(waSame(cat[j],h))ok=false;
   use[i]=ok;if(ok)atomicAdd(count,1);
}
KERNEL void waGN(const double*r,const Quality*q,double scale,double*G,int*bad){
   int i=blockIdx.x,j=blockIdx.y,t=threadIdx.x;
   if(i>j)return;
   if(t==0&&i==j&&(q[2*i+1].bad||q[2*i+2].bad))atomicAdd(bad,1);
   double v=0.;
   for(int k=t;k<NR;k+=blockDim.x){
      double a=r[(2*i+1)*NR+k]-r[(2*i+2)*NR+k];
      double b=r[(2*j+1)*NR+k]-r[(2*j+2)*NR+k];
      v=fma(a,b,v);
   }
   double u=sumblock(v)*.5/(wmStep(i,scale)*wmStep(j,scale));
   if(!t)G[i*WPN+j]=G[j*WPN+i]=u;
}
// First column of the solve is replaced by the affine offset. Other
// columns are immaterial. g = grad(S-mu a). Active slacks remain signed.
KERNEL void waAffine(double*H,double*A,const double*g,const double*c){
   int t=threadIdx.x;
   if(t<NZ)H[t*WPN+NZ]=g[t];
   if(t<NC)A[t*WPN+NZ]=c[t];
}
KERNEL void waValue(const double*grad,const double*center,const double*S,const double*slack,
                   const int*act,int ma,double*out){
   int i=threadIdx.x;
   if(i<WAM){
      double v=grad[NZ+i];
      for(int j=0;j<NZ;j++)v=fma(grad[j],S[WAM*j+i],v);
      for(int j=0;j<ma;j++)v=fma(-slack[act[j]],S[WAM*(NZ+j)+i],v);
      out[i]=v;
   }
}
KERNEL void waBuild(const Lens*s,const Glass*cat,const int*use,int n,const double*v,
                    const double*R,const double*S,WAFeat*Y){
   int i=threadIdx.x+blockIdx.x*blockDim.x;
   if(i>=8*n)return;
   int k=i/n,u=i%n;
   WAFeat&z=Y[i];z.valid=0.;if(!use[u])return;
   Glass old=material(*s,k),g=cat[u];if(waSame(old,g))return;
   Lens a=*s;subst(a,k,g);
   double org[NZ],now[NZ];encode(*s,org);encode(a,now);
   double x[6];coords(old,x);coords(g,z.d);
   double span=0.;
   for(int j=0;j<6;j++)z.d[j]-=x[j];
   for(int j=0;j<3;j++){
       span+=sq((g.n[j]-old.n[j])/.19)/3.+sq((g.a[j]-old.a[j])/.13)/3.;
   }
   span+=sq(z.d[1]/.7)+sq(z.d[2]/.7);
   for(int j=0;j<WAM;j++)z.r[j]=waDot(R+WAM*j+6*k,z.d);
   for(int j=0;j<NZ;j++){
      z.dz[j]=waDot(S+WAM*j+6*k,z.d);
      z.net[j]=(z.dz[j]+now[j]-org[j])*waNorm(j);
   }
   z.linear=waDot(v+6*k,z.d);z.quadratic=.5*waDot(z.r+6*k,z.d);
   z.span=span;z.valid=1.;
}
DEV void waMin(double &v,int &id){
   for(int h=16;h;h/=2){
       double w=__shfl_xor_sync(0xffffffff,v,h);
       int j=__shfl_xor_sync(0xffffffff,id,h);
       if(w<v||(v==w&&j<id)){v=w;id=j;}
   }
}
DEV int waShell(double d){
   return d<.0625?0:d<.25?1:d<1.?2:d<4.?3:d<16.?4:5;
}
// One u per block. For each trust shell keep names from both a first-
// and second-order ranking. The step size is diagnostic, not a score.
KERNEL void waPairs(int n,int pair,const WAFeat*Y,int original2,int original3,
                    double*cost,int*ids,unsigned long long*count){
   int u=blockIdx.x,t=threadIdx.x,i,j;waSlots(pair,i,j);
   __shared__ WAFeat x;
   if(!t)x=Y[i*n+u];
   __syncthreads();
   if(!x.valid)return;
   double v[WAB*WAS];int pos[WAB*WAS],valid=0;
   for(int r=0;r<WAB*WAS;r++){v[r]=1.e70;pos[r]=-1;}
   for(int b=t;b<(i==j?1:n);b+=blockDim.x){
       const auto&y=Y[j*n+b];
       if(i!=j&&!y.valid)continue;
       // The cemented interface must separate distinct catalogue records.
       // Matching real n with genuinely different extinction is permitted.
       int e3=i==2?u:j==2?b:original2;
       int e4=i==3?u:j==3?b:original3;
       if(e3==e4)continue;
       double lin=x.linear,q=x.quadratic,d=x.span;valid++;
       if(i!=j){
           lin+=y.linear;q+=y.quadratic+waDot(x.r+6*j,y.d);
           d+=y.span;
       }
       for(int r=0;r<NZ;r++)d+=sq(x.net[r]+(i==j?0.:y.net[r]));
       int l=waShell(d);
       double value=lin+q;
       if(value<v[l]){v[l]=value;pos[l]=b;}
       if(lin<v[l+WAB]){v[l+WAB]=lin;pos[l+WAB]=b;}
   }
   __shared__ double vals[WAB*WAS][4];
   __shared__ int idx[WAB*WAS][4];
   for(int r=0;r<WAB*WAS;r++){
       waMin(v[r],pos[r]);if(!(t&31)){vals[r][t/32]=v[r];idx[r][t/32]=pos[r];}
   }
   for(int s=16;s>0;s/=2)valid+=__shfl_xor_sync(0xffffffff,valid,s);
   if(!(t&31)&&valid)atomicAdd(count+pair,(unsigned long long)valid);
   __syncthreads();
   if(t<WAB*WAS){
       int index=(pair*WAS*WAB+t)*n+u;
       double h=1.e60;int b=-1;
       for(int r=0;r<4;r++)if(vals[t][r]<h){h=vals[t][r];b=idx[t][r];}
       cost[index]=h;ids[index]=b;
   }
}
KERNEL void waOrder(double*cost,const int*other,int n,int limit,int*out){
   __shared__ double val[4];__shared__ int id[4],sel;
   int b=blockIdx.x,t=threadIdx.x;
   for(int j=0;j<limit;j++){
       double v=1.e50;int p=-1;
       for(int k=t;k<n;k+=blockDim.x){
           double h=cost[b*n+k];
           if(h<v){v=h;p=k;}
       }
       waMin(v,p);
       if(!(t&31)){val[t/32]=v;id[t/32]=p;}
       __syncthreads();
       if(t<32){
          v=t<4?val[t]:1.e58;p=t<4?id[t]:-1;waMin(v,p);
          if(t==0){
             sel=p;int*dst=out+2*(b*limit+j);
             if(p>=0){dst[0]=p;dst[1]=other[b*n+p];cost[b*n+p]=1.e55;}
          }
       }
       __syncthreads();
       if(sel<0)return;
   }
}


// Diagnostics and finite initial material models. Maintain primal and dual
// status separately. A proposal predicting a switch is retained for nonlinear
// constrained restoration, never labelled feasible from its quadratic value.
constexpr int WAD=20;
KERNEL void waTrial(const Lens*ref,const Glass*cat,int n,const WAFeat*Y,const double*center,
     const double*S,const double*A,const double*slack,const int*active,int ma,const double*mu,
     const int*ids,int limit,double portion,Lens*out,double*info){
   int i=blockDim.x*blockIdx.x+threadIdx.x;
   if(i>=WAP*WAS*WAB*limit)return;
   double*q=info+i*WAD;
   const int*index=ids+2*i;int u=index[0],v=index[1],a,b;
   waSlots(i/(limit*WAB*WAS),a,b);
   if(u<0||v<0){q[0]=-1.;out[i]=*ref;return;}
   const WAFeat&x=Y[a*n+u],&y=Y[b*n+v];bool duo=a!=b;
   double lin=x.linear,cur=x.quadratic,d=x.span;
   if(duo){lin+=y.linear;cur+=y.quadratic+waDot(x.r+6*b,y.d);d+=y.span;}
   double z[NZ],dx[NZ],mag=0.;
   for(int k=0;k<NZ;k++){
       dx[k]=x.dz[k]+(duo?y.dz[k]:0.);
       d+=sq(x.net[k]+(duo?y.net[k]:0.));
       mag=fmax(mag,fabs(dx[k]));
   }
   double primal=1.e9,dual=1.e9,vp=0.,vd=0.,tp=1.,td=1.,closing=0.;
   int first=-1,last=-1;
   for(int j=0;j<NC;j++){
       const double*g=A+WPN*j;
       double sl=slack[j]+dot29(g,center);
       double c=dot29(g,dx)+waDot(g+NZ+6*a,x.d)+(duo?waDot(g+NZ+6*b,y.d):0.);
       int r=-1;
       for(int l=0;l<ma;l++)if(active[l]==j){r=l;break;}
       if(r<0){
           if(sl+c<primal){primal=sl+c;first=j;}
           vp-=fmin(sl+c,0.);
           if(c<0.)tp=fmin(tp,fmax(0.,-sl/c));
       }else{
           closing=fmax(closing,fabs(sl+c));
           const double*h=S+(NZ+r)*WAM;
           double m=mu[j]+center[NZ+r],u0=waDot(h+6*a,x.d)+(duo?waDot(h+6*b,y.d):0.);
           if(m+u0<dual){dual=m+u0;last=j;}
           vd-=fmin(m+u0,0.);
           if(u0<0.)td=fmin(td,fmax(0.,-m/u0));
       }
   }
   q[0]=a;q[1]=duo?b:-1;q[2]=u;q[3]=duo?v:-1;
   q[4]=lin;q[5]=cur;q[6]=lin+cur;q[7]=sqrt(d);q[8]=mag;q[9]=primal;q[10]=dual;
   q[11]=tp;q[12]=td;q[13]=vp;q[14]=vd;q[15]=closing;q[16]=first;q[17]=last;
   q[18]=(i/(limit*WAB))%WAS;q[19]=(i/limit)%WAB;
   Lens w=*ref;
   for(int t=0;t<(duo?2:1);t++){
       int l=t?b:a;const WAFeat&f=t?y:x;
       if(portion==1.)subst(w,l,cat[t?v:u]);
       else{
          double base[6];coords(material(w,l),base);
          for(int j=0;j<6;j++)base[j]+=portion*f.d[j];
          subst(w,l,raw(base));
       }
   }
   encode(w,z);
   for(int k=0;k<NZ;k++)z[k]+=center[k]+portion*dx[k];
   chart(w,z);out[i]=w;
}
KERNEL void waRecenter(const double*c,const int*act,int ma,const double*P,const double*info,
                        const Quality*stat,Lens*states){
   int i=blockIdx.x,t=threadIdx.x;
   if(info[i*WAD]<0.||stat[i].bad)return;
   __shared__ double z[NZ],dz[NZ],limit;
   if(t<NZ){
       double v=0.;
       for(int k=0;k<ma;k++)v=fma(P[t*WAM+k],c[NC*i+act[k]],v);
       dz[t]=v;
   }
   __syncthreads();
   if(!t){
       double mag=0.;encode(states[i],z);
       for(int k=0;k<NZ;k++)mag=fmax(mag,fabs(dz[k]));
       limit=fmin(1.,.35/fmax(1.e-12,mag));
       for(int j=0;j<NZ;j++)z[j]+=dz[j]*limit;
       chart(states[i],z);
   }
}
// For each shell and each slot pair store strong samples as well as those
// rapidly changing active set. These metrics never replace the dense score.
KERNEL void waScreen(int m,const double*info,const Quality*init,const Quality*end,
                     double portion,double base,double*rec,double*rank,int*counts){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=m)return;
    const double*r=info+i*WAD;
    if(r[0]<0.)return;
    double*y=rec+i*8;
    const Quality&u=init[i],&v=end[i];
    y[0]=u.bad;y[1]=u.slack;y[2]=v.bad;y[3]=v.slack;y[4]=v.v;y[5]=v.flux;
    y[6]=v.v-base;y[7]=r[4]*portion+r[5]*portion*portion;
    int*ct=counts+int(r[18])*8;
    atomicAdd(ct,1);
    if(r[6]<0.)atomicAdd(ct+1,1);
    if(r[9]<0.||r[10]<0.)atomicAdd(ct+2,1);
    if(r[9]>=0.&&r[10]>=0.&&r[6]<0.)atomicAdd(ct+3,1);
    if(!v.bad&&v.v>0.&&isfinite(v.v+v.slack)){
       atomicAdd(ct+4,1);
       if(v.slack>=-1.e-7)atomicAdd(ct+5,1);
       if(v.v<base)atomicAdd(ct+6,1);
       if(v.v<base&&v.slack>=-1.e-7)atomicAdd(ct+7,1);
       double h=fmax(-v.slack,0.),pen=h*.001+.002*h*h;
       rank[i]=v.v+pen;
       rank[m+i]=y[7]+fmax(0.,-r[9])*.0003+fmax(0.,-r[10])*.05;
       rank[2*m+i]=(r[9]<0.||r[10]<0.)?v.v+pen*.5:1.e60;
       rank[3*m+i]=r[6];
    }
}
// Prefix of proposals per mode. Remove exact duplicates within each
// list using GPU identifiers. Quotas are per score, not per host row.
KERNEL void waSelect(int m,int take,const double*info,const double*rank,int*ix,int*n){
    __shared__ double val[8];__shared__ int id[8],sel;
    int mode=blockIdx.x,t=threadIdx.x;
    int*picks=ix+mode*take;
    for(int j=0;j<take;j++){
       double v=1.e50;int p=-1;
       for(int u=t;u<m;u+=blockDim.x){
          double q=rank[mode*m+u];
          if(q>=v)continue;
          const double*a=info+WAD*u;
          bool valid=a[0]>=0.;
          for(int k=0;k<j&&valid;k++){
             const double*b=info+WAD*picks[k];
             if(a[0]==b[0]&&a[1]==b[1]&&a[2]==b[2]&&a[3]==b[3])valid=false;
          }
          if(valid){v=q;p=u;}
       }
       waMin(v,p);
       if(!(t&31)){val[t/32]=v;id[t/32]=p;}
       __syncthreads();
       if(t<32){
          v=t<8?val[t]:1.e58;p=t<8?id[t]:-1;waMin(v,p);
          if(!t){sel=p;if(p>=0){picks[j]=p;n[mode]=j+1;}}
       }
       __syncthreads();
       if(sel<0)return;
    }
}

