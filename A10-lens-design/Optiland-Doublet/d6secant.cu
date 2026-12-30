// Dispersion atlas in the two real d indices. Both ranking arms see the
// same geometry and the same colour/geometry columns on the same rays.
#define SDEV __device__ __forceinline__
#define SNV __device__ __noinline__
#define SGK extern "C" __global__
constexpr int SG=7,SC=7,SR=14,SK=12;
struct SGram {
    double basic[7][7],lift[7][7],gap[7],slope,base,condition;
    int valid;
};
SDEV double sgOffset(int i){
    return .0085*i+.00105*i*i*i;
}
SDEV int sgCell(double d,int k){
    int pos=k;
    for(int j=-k;j<k;j++)if(d<=.5*(sgOffset(j)+sgOffset(j+1))){pos=j;break;}
    return pos+k;
}
SDEV void sgShift(const double*Z,const double*g,const double*h,double*z){
    // At d preserve both surface powers and all reduced distances. The
    // on-axis d focus and independent defocus therefore stay fixed.
    double a=(g[1]-1.)/(h[1]-1.),b=(g[4]-1.)/(h[4]-1.);
    z[0]=Z[0]*a;z[1]=Z[1]*a;z[2]=Z[2]*b;
    z[3]=Z[3]*h[1]/g[1];z[4]=Z[4];z[5]=Z[5]*h[4]/g[4];
    z[6]=Z[6];z[7]=.5;z[8]=.99999998;
}
SDEV void sgRefract(const double*old,double n,double*out){
    out[1]=n;
    for(int j=0;j<=2;j+=2)out[j]=n+(old[j]-old[1])*(n-1.)/(old[1]-1.);
}
SGK void sgGrid(int k,int h,const double*X,const double*G,double*Z,double*L,int*S){
   int i=threadIdx.x+blockIdx.x*blockDim.x;
   if(i>=2*h)return;
   int b=i/h,q=i%h,width=2*k+1;
   const double*g=G+6*b;double*u=L+6*i;
   sgRefract(g,fmax(1.29,g[1]+sgOffset(q/width-k)),u);
   sgRefract(g+3,fmax(1.29,g[4]+sgOffset(q%width-k)),u+3);
   sgShift(X+9*b,g,u,Z+9*i);S[i]=10;
}
SDEV void sgLens(const double*s,const double*g,XLens&v){
   for(int j=0;j<4;j++){v.c[j]=s[j];v.g[j]=s[4+j];v.im[j]=(j&1)?-1:(j>>1);}
   for(int j=0;j<6;j++)v.n[j]=g[j];
   v.count=4;v.stop=-1;v.rad=6.25;v.A=1.;v.B=0.;
}
// Data matrix [current residual, two d-index changes, two F/d
// increments, two C/d increments, seven geometry corrections]. Two
// dispersion modes: chord to d; local tangent at the actual wavelength.
struct SRow {
    double x[SR],y[SR];
};
SDEV void sgRay(int j,double&t,double&x,double&y){
   int f=j/SK,k=j%SK;
   t=.026179938779914943*f;
   const double l[]={.1127016653792583115,.5,.8872983346207416885};
   double r=sqrt(l[k%3]);
   const double s[]={.38268343236508977173,.92387953251128675613};
   x=r*s[(k/3==1||k/3==2)];y=r*s[!(k/3==1||k/3==2)]*(k/3<2?1.:-1.);
}
SDEV double sgW(int j){return (j%3==1?4./9.:5./18.)/(4.*3.*3.);}
SNV bool sgTrace(const double*z,const double*g,int w,double t,double x,double y,double*out,int&count){
    double s[10],v[2],R[4]={},walk=1.e60,cl=1.;
    if(!(z[0]>=0.)||!model_atlas(z,g,s))return false;
    count++;
    return fixed6(s,g,10,w,t,x*6.25,y*6.25,v,out,R,walk,cl);
}
SNV bool sgFill(const double*z,const double*g,SRow*both,int w,double t,double x,double y,int&count,double&closure){
    double s[10],v[2];
    if(!(z[0]>=0.)||!model_atlas(z,g,s)||!sgTrace(z,g,w,t,x,y,v,count))return false;
    SRow&out=both[0];
    out.x[0]=v[0];out.y[0]=v[1]-s[9]*tan(t);
    // Symmetric differences in the d-index and shape coordinates.
    for(int j=0;j<9;j++){
        double q[2][2];
        double d=j<2?.000003:.000008;
        if(j==2)d=fmin(d,.35*z[0]);
        if(j==6)d=fmin(d,.35*z[4]);
        if(!(d>1.e-11))return false;
        for(int l=0;l<2;l++){
            double h=(l?d:-d),r[9],n[6];
            for(int b=0;b<6;b++)n[b]=g[b];
            if(j<2){
                double nd=(g[3*j+1]-1.)/(1.-h)+1.;
                sgRefract(g+3*j,nd,n+3*j);sgShift(z,g,n,r);
            }else{
                for(int b=0;b<9;b++)r[b]=z[b];r[j-2]+=h;
            }
            if(!sgTrace(r,n,w,t,x,y,q[l],count))return false;
        }
        int a=j<2?j+1:j+5;
        out.x[a]=(q[1][0]-q[0][0])/(2.*d);out.y[a]=(q[1][1]-q[0][1])/(2.*d);
    }
    for(int j=3;j<=6;j++)out.x[j]=out.y[j]=0.;
    both[1]=out;
    if(w==1)return true;
    XLens lens;sgLens(s,g,lens);
    for(int i=0;i<2;i++){
        XImage rows[4];double info[3];int dummy=0;count+=2;
        if(!xDisp<2>(lens,w,i?w:1,t,x,y,rows,info,dummy))return false;
        closure=fmax(closure,fmax(info[0],fmax(fabs(v[0]-rows[0].x),fabs(v[1]-rows[0].y))));
        for(int j=0;j<2;j++){
            int p=3+w+j;
            both[i].x[p]=rows[2+j].x*(g[3*j+1]-1.);
            both[i].y[p]=rows[2+j].y*(g[3*j+1]-1.);
        }
    }
    return closure<1.e-8;
}
SGK void sgFields(int n,const double*Z,const double*G,SRow*data,int*bad,int*nr,double*err){
    int k=blockIdx.x*blockDim.x+threadIdx.x;if(k>=n*9*SK)return;
    int idx=k/(9*SK),u=k%(9*SK),j=u%(3*SK),w=u/(3*SK);
    double t,x,y;sgRay(j,t,x,y);int count=0;double e=0.;
    SRow b[2]={};
    bool ok=sgFill(Z+idx*9,G+idx*6,b,w,t,x,y,count,e);
    if(!ok)atomicAdd(bad+idx,1);
    data[2*k]=b[0];data[2*k+1]=b[1];
    nr[k]=count;err[k]=e;
}

// Integrate about one common centroid per field. x is evaluated on the
// positive half of the circular pupil and reflected. The mean x is zero.
SGK void sgGram(int n,const SRow*rows,const int*bad,double*h){
    int idx=blockIdx.x,arm=blockIdx.y,t=threadIdx.x;
    if(idx>=n||bad[idx])return;
    int a=t/SR,b=t%SR;if(t>=SR*SR||b>a)return;
    double val=0.;
    for(int f=0;f<3;f++){
        double x=0.,y=0.;
        for(int w=0;w<3;w++)for(int j=0;j<SK;j++){
            const SRow&v=rows[2*(idx*9*SK+(3*w+f)*SK+j)+arm];
            double z=sgW(j);
            x+=z*v.y[a];y+=z*v.y[b];
            val+=z*(v.x[a]*v.x[b]+v.y[a]*v.y[b]);
        }
        val-=3.*x*y;
    }
    double*B=h+(2*idx+arm)*SR*SR;
    B[SR*a+b]=B[SR*b+a]=val*2500.;
}
SGK void sgInverse(int n,const int*bad,const double*gram,double reg,SGram*out){
   int k=blockIdx.x*blockDim.x+threadIdx.x;
   if(k>=2*n)return;
   SGram&m=out[k];m.valid=0;
   if(bad[k/2])return;
   const double*H=gram+k*SR*SR;
   double f[7][14]={};
   m.base=H[0];m.condition=1.e99;
   for(int i=0;i<7;i++){
       for(int j=0;j<7;j++)f[i][j]=H[(7+i)*SR+7+j];
       f[i][i]+=reg/sq6(unit_atlas[i]);f[i][7+i]=1.;
   }
   for(int i=0;i<7;i++){
        double a=f[i][i];m.condition=fmin(m.condition,a);
        if(!(a>1.e-12))return;
        for(int b=0;b<14;b++)f[i][b]/=a;
        for(int j=0;j<7;j++)if(i!=j){
            double u=f[j][i];
            for(int b=0;b<14;b++)f[j][b]-=u*f[i][b];
        }
   }
   m.slope=1./f[4][11];
   if(!(m.slope>0.))return;
   for(int a=0;a<7;a++){
       m.gap[a]=m.slope*f[a][11];
       for(int j=0;j<7;j++){
           double v=0.;
           for(int b=0;b<7;b++)v-=f[a][7+b]*H[(7+b)*SR+j];
           m.lift[a][j]=v;
       }
   }
   for(int a=0;a<7;a++)for(int j=0;j<7;j++){
       double v=H[a*SR+j];
       for(int b=0;b<7;b++)v+=H[a*SR+7+b]*m.lift[b][j];
       m.basic[a][j]=v;
       if(!isfinite(v))return;
   }
   m.valid=1;
}
struct SGuess{
   double feature[7],step[7],pred,base,delta,maxmove;
   int cell;
   SDEV void attr(int j,const double*r,const double*t){
       feature[1+j]=(t[1]-r[1])/(t[1]-1.);
       for(int w=0;w<=2;w+=2)feature[3+w+j]=(t[w]-t[1])/(t[1]-1.)-(r[w]-r[1])/(r[1]-1.);
   }
   SDEV double dot(const double*v)const{
       double z=0.;for(int j=0;j<7;j++)z+=v[j]*feature[j];return z;
   }
   SNV bool evaluate(const double*z,const double*g,const double*t,const SGram&q,double radius,double price,bool transport){
       if(!q.valid)return false;
       feature[0]=1.;attr(0,g,t);attr(1,g+3,t+3);
       base=0.;for(int i=0;i<7;i++)base+=feature[i]*dot(q.basic[i]);
       double d=dot(q.lift[4]);
       delta=fmax(0.,.0000005-z[4]-d);
       pred=base+q.slope*delta*delta+
         price*(sq6(feature[1]) +sq6(feature[2])+25.*(sq6(feature[3])+sq6(feature[4])+sq6(feature[5])+sq6(feature[6])));
       if(!(pred>=0.&&isfinite(pred)))return false;
       if(!transport)return true;
       maxmove=0.;
       for(int i=0;i<7;i++){
            step[i]=dot(q.lift[i])+q.gap[i]*delta;
            maxmove=fmax(maxmove,fabs(step[i]/unit_atlas[i]));
       }
       double scale=radius/fmax(radius,maxmove);
       if(step[0]<0.)scale=fmin(scale,-.985*z[0]/step[0]);
       for(int i=3;i<=5;i++)if(step[i]<0.)
         scale=fmin(scale,.999*(z[i]-(i==4?.0000004:.200001))/(-step[i]));
       for(int i=0;i<7;i++)step[i]*=fmax(0.,scale);
       return true;
   }
};
SGK void sgMap(int n,int k,const double*base,const double*cat,int*rank){
   int i=blockIdx.x*blockDim.x+threadIdx.x;
   if(i>=4*n)return;
   rank[i]=sgCell(cat[3*(i%n)+1]-base[(i/n)*3+1],k);
}
SDEV int sgOwner(int n,int k,int B,int i,int j,const int*which){
   int w=2*k+1;which+=2*n*B;
   return B*w*w+which[i]*w+which[n+j];
}
SDEV bool sgDifferent(const double*g,const double*base){
    for(int j=0;j<2;j++){
        bool a=false;for(int i=0;i<6;i++)a|=g[i]!=base[6*j+i];
        if(!a)return false;
    }
    return true;
}
SGK void sgScan(int n,int k,int b,int start,int count,const double*cat,const int*use,const int*where,
    const double*base,const double*Z,const double*G,const SGram*model,double price,double*cost,int*ledger){
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    int p=start+id,i=p/n,j=p%n;
    double*row=cost+p;
    row[0]=row[n*n]=1.e60;
    if(!use[i]||!use[j])return;
    double t[6];
    for(int u=0;u<3;u++){t[u]=cat[3*i+u];t[3+u]=cat[3*j+u];}
    int c=sgOwner(n,k,b,i,j,where);
    if(!sgDifferent(t,base))return;
    atomicAdd(ledger,1);
    if(!model[2*c].valid||!model[2*c+1].valid)return;
    atomicAdd(ledger+1,1);
    for(int a=0;a<2;a++){
        SGuess guess;
        if(!guess.evaluate(Z+9*c,G+6*c,t,model[2*c+a],1.,price,false))continue;
        atomicAdd(ledger+2+a,1);
        row[a*n*n]=guess.pred;
    }
}

static_assert(sizeof(SGram)==109*sizeof(double),"SGram alignment");
static_assert(sizeof(SRow)==28*sizeof(double),"SRow alignment");
SGK void sgPick(int n,int k,int b,int L,int seed,const double*cat,const int*where,
    const double*Z,const double*G,const SGram*model,double price,double radius,
    const double*cost,double*X,double*gn,int*ids,int*slots,double*diag,int*bad){
   int arm=blockIdx.y,t=threadIdx.x;
   double best=1.e55;int winner=-1;
   for(int block=t;block*L<n*n;block+=128){
       int p=block*L+(blockIdx.x+37*block+seed)%L;
       if(p>=n*n)continue;
       double w=cost[arm*n*n+p];
       if(before6(w,p,best,winner)){best=w;winner=p;}
   }
   __shared__ double val[128];__shared__ int cand[128];
   minimum6(best,winner,val,cand);
   if(t)return;
   int p=cand[0];if(p<0){atomicAdd(bad,1);return;}
   int i=p/n,j=p%n,c=sgOwner(n,k,b,i,j,where);
   const double*z=Z+9*c,*g=G+6*c;
   const SGram&m=model[2*c+arm];
   double a[6];for(int l=0;l<3;l++){a[l]=cat[3*i+l];a[3+l]=cat[3*j+l];}
   SGuess v;
   if(!v.evaluate(z,g,a,m,radius,price,true)||fabs(v.pred-val[0])>1.e-10){
       atomicAdd(bad,1);return;
   }
   double h[9];for(int l=0;l<9;l++)h[l]=z[l]+(l<7?v.step[l]:0.);
   double nominal[9],corrected[9];
   sgShift(z,g,a,nominal);sgShift(h,g,a,corrected);
   double R[60],q0,p0,q1,p1;int rays=0;
   bool ok0=small_atlas(nominal,a,10,R,q0,p0,rays),ok1=small_atlas(corrected,a,10,R,q1,p1,rays);
   for(int l=0;l<=1;l++){
       int idx=(4*b+2*arm+l)*L+blockIdx.x;
       for(int r=0;r<6;r++)gn[idx*6+r]=a[r];
       for(int r=0;r<9;r++)X[idx*9+r]=(l?corrected:nominal)[r];
       ids[idx*2]=i;ids[idx*2+1]=j;slots[idx]=10;
   }
   double*r=diag+12*((2*b+arm)*L+blockIdx.x);
   r[0]=c;r[1]=m.base;r[2]=v.base;r[3]=v.delta;r[4]=v.pred;r[5]=v.maxmove;
   r[6]=ok0?q0:1.e60;r[7]=ok1?q1:1.e60;r[8]=p0;r[9]=p1;r[10]=rays;r[11]=m.condition;
}
SGK void sgReset(int n,const double*old,double*z,int*failed,int*stat){
   int k=threadIdx.x+blockIdx.x*blockDim.x;
   if(k>=n)return;
   if(failed[k]>0)return;
   for(int j=0;j<9;j++)z[9*k+j]=old[9*k+j];
   atomicAdd(stat,1);
}

