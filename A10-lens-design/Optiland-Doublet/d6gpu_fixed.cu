// Independent forward trace at the delivered sensor, slots 0 and 10.
// Ray starts on the plane tangent to the first cap, except that aiming on
// the spherical front stop prescribes a point ON the cap. Absolute axial
// coordinates and Snell normals are used throughout. No common-focus update.
__device__ inline double sag6(double c,double rho2){
    return c*rho2/(1.+sqrt(1.-c*c*rho2));
}
__device__ inline bool fixed6(const double *s,const double *g,int mode,int w,
                    double ang,double x,double y,double *u,double *v,double *R,double &step,double &cl){
    if(!(mode==0||mode==10))return false;
    double prev=0.,z=0.,l=0.,m=sin(ang),n=cos(ang),n0=1.;
    for(int j=0;j<4;j++){
        double c=s[j],n1=(j==0?g[w]:(j==2?g[3+w]:1.));
        double dx=x,dy=y,dz=prev-z;
        if(j==0&&mode==0)dz=sag6(c,x*x+y*y);
        double a=n-c*(dx*l+dy*m+dz*n),b=c*(dx*dx+dy*dy+dz*dz)-2.*dz;
        double disc=a*a-c*b;
        // The ray starts on the PREVIOUS cap. A long translation to a
        // concave vertex can make a negative even for normal incidence.
        // Select the positive-incidence root, avoiding cancellation.
        if(!(disc>0.))return false;
        double dist=j==0&&mode==0?0.:(a>0.?b/(a+sqrt(disc)):(a-sqrt(disc))/c);
        if(!(dist>=0.))return false;
        if(j>0||mode==10)step=fmin(step,dist);
        x+=l*dist;y+=m*dist;prev=z+dz+n*dist;
        double nx=-c*x,ny=-c*y,nz=1.-c*(prev-z);
        if(!(nz>0.)||!(fabs(prev-z-sag6(c,x*x+y*y))<1.e-8))return false;
        R[j]=fmax(R[j],x*x+y*y);
        double ci=nx*l+ny*m+nz*n,eta=n0/n1,t=1.-eta*eta*(1.-ci*ci);
        if(!(ci>0.&&t>0.))return false;
        double ct=sqrt(t),r=ct-eta*ci;
        cl=fmin(cl,fmin(ci,ct));
        l=eta*l+nx*r;m=eta*m+ny*r;n=eta*n+nz*r;
        if(!(n>0.))return false;
        n0=n1;z+=s[4+j];
    }
    if(!(z>prev))return false;
    u[0]=l/n;u[1]=m/n;
    v[0]=x+(z-prev)*u[0];v[1]=y+(z-prev)*u[1];
    return isfinite(v[0])&&isfinite(v[1]);
}
extern "C" __global__ void bundles6(const double *s,const double *g,const int *S,const double *P,int N,double *out){
    int pair=blockIdx.x,b=blockIdx.y,f=pair/3,k=pair%3,i=threadIdx.x;
    s+=16*b;g+=6*b;
    double ang=.0043633231299858239423*f,ideal=s[9]*tan(ang);
    // q[0..6] pupil means x,y,u,v,r²,r.v,v² ; 7 chief D ; 8 invalid count
    double q[15]={};
    double R[4]={},walk=1.e100,cl=1.;
    for(int j=i;j<N;j+=blockDim.x){
        double slope[2],pos[2];
        bool ok=fixed6(s,g,S[b],k,ang,P[3*j]*s[8],P[3*j+1]*s[8],slope,pos,R,walk,cl);
        if(!ok){q[8]+=1.;continue;}
        double x=pos[0],y=pos[1]-ideal,u=slope[0],v=slope[1],w=P[3*j+2];
        q[0]+=w*x;q[1]+=w*y;q[2]+=w*u;q[3]+=w*v;
        q[4]+=w*(x*x+y*y);q[5]+=w*(x*u+y*v);q[6]+=w*(u*u+v*v);
        if(f&&k==1&&j==0)q[7]=fabs(y/ideal);
    }
    q[9]=-walk;q[10]=-cl;
    for(int h=0;h<4;h++)q[11+h]=R[h];
    __shared__ double tmp[15][128];
    for(int h=0;h<15;h++)tmp[h][i]=q[h];
    __syncthreads();
    for(int off=64;off>0;off/=2){
        if(i<off)for(int h=0;h<15;h++)tmp[h][i]=h<9?tmp[h][i]+tmp[h][i+off]:fmax(tmp[h][i],tmp[h][i+off]);
        __syncthreads();
    }
    if(!i)for(int h=0;h<15;h++)out[(39*b+pair)*15+h]=tmp[h][0];
}
// G includes geometric residual and shared field defocus, C is colour
// separation in the defocus projections plus lateral centroid variance.
// Their sum equals the direct error in um², summed over scoring fields.
extern "C" __global__ void audit6(const double *s,const double *g,const int *S,const double *out,
                                  const double *ref,int B,double *metrics,int *abortflag){
    int b=blockIdx.x*blockDim.x+threadIdx.x;
    if(b>=B)return;
    s+=16*b;g+=6*b;out+=39*15*b;metrics+=18*b;
    double R[4]={},miss=0.,walk=1.e100,cl=1.,dist=0.,G=0.,C=0.,total=0.;
    for(int f=0;f<13;f++){
        double x=0.,y=0.,v=0.,cc=0.,sep=0.,w=0.,t=0.;
        for(int k=0;k<3;k++){
            const double *p=out+15*(3*f+k);
            double a=p[6]-sq6(p[2])-sq6(p[3]),u=p[5]-p[0]*p[2]-p[1]*p[3];
            x+=p[0];y+=p[1];v+=p[4];cc+=sq6(p[0])+sq6(p[1]);
            sep+=u*u/fmax(a,1.e-30);w+=a;t+=u;
            dist=fmax(dist,p[7]);miss+=p[8];walk=fmin(walk,-p[9]);cl=fmin(cl,-p[10]);
            for(int j=0;j<4;j++)R[j]=fmax(R[j],p[11+j]);
        }
        if(f==0||f==6||f==12){
            double cen=(x*x+y*y)/3.,ax=sep-t*t/fmax(w,1.e-30);
            total+=(v-cen)/.0036;
            G+=(v-cc-ax)*1.e6/3.;C+=(cc-cen+ax)*1.e6/3.;
        }
    }
    double r1=sqrt(fmax(R[0],R[1]))*1.001,r2=sqrt(fmax(R[2],R[3]))*1.001;
    double rad[4]={r1,r1,r2,r2},gap=1.e100,edge=1.e100,cap=1.;
    for(int i=0;i<4;i++){
        cap=fmin(cap,1.-fabs(s[i])*rad[i]);
        double z=0.;
        for(int j=i+1;j<4;j++){
            z+=s[3+j];
            double h=fmin(rad[i],rad[j]),d=z+sag6(s[j],h*h)-sag6(s[i],h*h);
            if(i%2==0&&j==i+1)edge=fmin(edge,d);
            else gap=fmin(gap,fmin(z,d));
        }
    }
    Matrix6 d=train6(s,g[1],g[4]),F=train6(s,g[0],g[3]),C0=train6(s,g[2],g[5]);
    double focal=-1./d.c,fc=fabs(F.a/F.c-C0.a/C0.c);
    double n=g[1],m=g[4],p=(n-1.)*(s[0]-s[1]+(n-1.)/n*s[4]*s[0]*s[1]),
        q=(m-1.)*(s[2]-s[3]+(m-1.)/m*s[6]*s[2]*s[3]),v=vd6(g)-vd6(g+3);
    bool ok=miss==0.&&dist<=.005&&walk>=0.&&cl>0.&&cap>0.&&gap>=0.&&edge>=1.&&
        s[4]>=2.&&s[6]>=2.&&s[7]>=60.&&focal>=99.&&focal<=101.&&fc<=.1&&
        v*p>0.&&v*q<0.&&fabs(s[8]-6.25)<1.e-8&&(S[b]==0||(S[b]==10&&s[0]>=0.))&&isfinite(total);
    metrics[0]=total;metrics[1]=G;metrics[2]=C;metrics[3]=ok;metrics[4]=miss;metrics[5]=dist;
    metrics[6]=fc;metrics[7]=focal;metrics[8]=edge;metrics[9]=gap;metrics[10]=cap;
    metrics[11]=r1;metrics[12]=r2;metrics[13]=walk;metrics[14]=cl;metrics[15]=p;metrics[16]=q;
    metrics[17]=ref?total-ref[b]:0.;
    if(ref&&(!ok||!(fabs(metrics[17])<=2.e-11)))atomicExch(abortflag,1);
}
// Read radii and vertex separations from the actual pinned export. The
// submitted sensor is the last thickness. No refocus and no use of stored z.
extern "C" __global__ void archived6(int B,const double *data,const double *g,double *st){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=B)return;
    data+=i*9;g+=6*i;double *s=st+16*i;
    for(int j=0;j<4;j++){s[j]=1./data[j];s[j+4]=data[j+4];}
    Matrix6 v=train6(s,g[1],g[4]);
    s[8]=data[8];s[9]=-1./v.c;
}
// Tie-breaking by the denser grid after requiring BOTH sets of checks to
// pass. The archive and challenger are kept separate even on equal scores.
// The comparative columns are GPU arithmetic, not serialized JSON post-hoc
// comparisons on the host.
extern "C" __global__ void summary6(int B,const double *r,const double *d,const double *g,const double *src,
                                  const double *official,int *index,double *stats){
    int a=threadIdx.x;
    if(a>=4)return;
    double best=1.e90;int id=-1,count=0;
    for(int k=0;k<B;k++){
        if(r[18*k+3]!=1.||d[18*k+3]!=1.)continue;
        bool same1=true,same2=true;
        for(int j=0;j<6;j++){same1&=g[6*k+j]==src[j];same2&=g[6*k+j]==src[j+6];}
        if((a==1&&(same1||same2))||(a==2&&!same1)||(a==3&&!same2))continue;
        count++;
        if(d[18*k]<best){best=d[18*k];id=k;}
    }
    index[a]=id;stats+=a*9;
    stats[0]=count;
    if(id<0)return;
    d+=18*id;r+=18*id;
    stats[1]=r[0];stats[2]=d[0];stats[3]=r[0]-official[0];
    stats[4]=100.*(r[0]/official[0]-1.);
    stats[5]=r[0]-official[1];
    stats[6]=r[1];stats[7]=r[2];stats[8]=r[0]-(r[1]+r[2])/1200.;
}
