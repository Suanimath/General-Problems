// E2,4,5,6,7 with the three high-absorption lenses held at the anchor.
// A local domain cutoff applies per slot only. All graph couplings remain.
constexpr int WT=5;
KERNEL void wtPack(int n,const int*slots,const WAFeat*src,int forbidden,
          double cutoff,int max_dim,int*map,WAFeat*F,int*dims){
    int i=blockIdx.x,a=slots[i],start=i*(n+1);
    map[start]=-1;F[start]=WAFeat{};F[start].valid=1.;
    int p=1;
    for(int j=0;j<n;j++){
        const WAFeat&q=src[a*n+j];
        if(q.valid&&q.span<=cutoff*cutoff&&!(a==3&&j==forbidden)){
            map[start+p]=j;F[start+p]=q;++p;
            if(p>=max_dim)break;
        }
    }
    dims[i]=p;
}
DEV double wtSelf(const WAFeat&x,double price){
    double s=x.span;
    for(int k=0;k<NZ;k++)s=fma(x.net[k],x.net[k],s);
    return x.linear+x.quadratic+price*s;
}
DEV double wtCross(const WAFeat&x,const WAFeat&y,int b,double price){
    double s=0.;
    for(int k=0;k<NZ;k++)s=fma(x.net[k],y.net[k],s);
    return waDot(x.r+6*b,y.d)+2.*price*s;
}
KERNEL void wtCost(int pitch,const int*slots,const WAFeat*F,double price,
                    int m,int stride,const int*n,const int*off,double*edge,double*u){
    int x=blockIdx.y,p=blockIdx.z,i=p/m,j=p%m,t=threadIdx.x+blockIdx.x*blockDim.x;
    if(i>j||x>=n[i])return;
    const WAFeat&f=F[i*pitch+x];
    if(i==j){if(!t)u[i*stride+x]=wtSelf(f,price);return;}
    if(t<n[j]){
        double v=wtCross(f,F[j*pitch+t],slots[j],price);
        edge[off[p]+n[j]*x+t]=edge[off[j*m+i]+n[i]*t+x]=v;
    }
}
// Brute force on a tiny product graph, independent of the packed edge
// materialization, messages, minima, ordering and beam width.
KERNEL void wtBrute(int pitch,const int*slots,const WAFeat*F,double price,const int*n,
          int count,int low,int high,double*out){
    int b=threadIdx.x+blockIdx.x*blockDim.x;if(b>=count)return;
    int x[WT],changes=0,v=b;
    for(int i=0;i<WT;i++){x[i]=v%n[i];changes+=x[i]>0;v/=n[i];}
    double r=0.;
    for(int i=0;i<WT;i++){
        const WAFeat&p=F[i*pitch+x[i]];r+=wtSelf(p,price);
        for(int j=0;j<i;j++)r+=wtCross(F[j*pitch+x[j]],p,slots[i],price);
    }
    out[b]=(changes>=low&&changes<=high)?r:1.e45;
}
KERNEL void wtSeed(const Lens*ref,const Glass*cat,int pitch,const int*slots,const WAFeat*F,
             const int*map,const double*center,const double*S,const double*A,const double*slack,
             const int*active,int ma,const double*mu,const double*grad,const double*red,
             const int*ids,int rows,double price,const double*expected,
             Lens*out,double*info,int*lens_id,double*error){
    int b=threadIdx.x+blockIdx.x*blockDim.x;if(b>=rows)return;
    double d[WAM]={},dz[NZ]={},net[NZ]={},span=0.,mag=0.;
    int changes=0;
    Lens w=*ref;
    for(int k=0;k<8;k++)lens_id[8*b+k]=-1;
    for(int i=0;i<WT;i++){
        int a=slots[i],ix=ids[b*WT+i];if(!ix)continue;
        int pos=pitch*i+ix,glass=map[pos];
        lens_id[8*b+a]=glass;
        const WAFeat&f=F[pos];++changes;
        subst(w,a,cat[glass]);span+=f.span;
        for(int k=0;k<6;k++)d[6*a+k]=f.d[k];
        for(int k=0;k<NZ;k++){dz[k]+=f.dz[k];net[k]+=f.net[k];}
    }
    double l=0.,c=0.,res=0.;
    for(int i=0;i<WAM;i++){
        double h=0.;
        for(int j=0;j<WAM;j++)h=fma(d[j],red[WAM*i+j],h);
        l=fma(d[i],grad[i],l);c=fma(.5*d[i],h,c);
    }
    double radius=span;
    for(int k=0;k<NZ;k++){
        double v=0.;for(int j=0;j<WAM;j++)v=fma(S[WAM*k+j],d[j],v);
        res=fmax(res,fabs(v-dz[k]));radius=fma(net[k],net[k],radius);
        mag=fmax(mag,fabs(dz[k]+center[k]));
    }
    double dual=1.e30,primal=1.e30,closing=0.,vp=0.,vd=0.,tp=1.,td=1.;
    int first=-1,last=-1;
    for(int j=0;j<NC;j++){
        double sl=slack[j],v=0.;int r=-1;
        for(int k=0;k<ma;k++)if(active[k]==j)r=k;
        for(int k=0;k<NZ;k++){
            sl=fma(A[j*WPN+k],center[k],sl);
            v=fma(A[j*WPN+k],dz[k],v);
        }
        for(int k=0;k<WAM;k++)v=fma(A[j*WPN+NZ+k],d[k],v);
        if(r<0){
            if(sl+v<primal){primal=sl+v;first=j;}
            vp-=fmin(sl+v,0.);
            if(v<0.)tp=fmin(tp,fmax(0.,-sl/v));
        }else{
            closing=fmax(closing,fabs(sl+v));double dm=0.,u=mu[j]+center[NZ+r];
            for(int k=0;k<WAM;k++)dm=fma(S[(NZ+r)*WAM+k],d[k],dm);
            if(u+dm<dual){dual=u+dm;last=j;}
            vd-=fmin(u+dm,0.);
            if(dm<0.)td=fmin(td,fmax(0.,-u/dm));
        }
    }
    double z[NZ];encode(w,z);
    for(int k=0;k<NZ;k++)z[k]+=center[k]+dz[k];
    chart(w,z);out[b]=w;
    double*q=info+b*WAD;
    q[0]=changes;q[1]=l+c+price*radius;q[2]=sqrt(span);q[3]=price;
    q[4]=l;q[5]=c;q[6]=l+c;q[7]=sqrt(radius);q[8]=mag;
    q[9]=primal;q[10]=dual;q[11]=tp;q[12]=td;q[13]=vp;q[14]=vd;q[15]=closing;
    q[16]=first;q[17]=last;q[18]=0.;q[19]=b;
    error[2*b]=fabs(expected[b]-q[1]);error[2*b+1]=res;
}
KERNEL void wtChoose(int n,const double*rank,const int*codes,int keep,int*target,int*num){
    int mode=blockIdx.x;int*t=target+mode*keep;
    for(int k=0;k<keep;k++){
        double score=1.e30;int row=-1;
        for(int i=0;i<n;i++){
            double cost=rank[mode*n+i];
            if(cost>=score||!isfinite(cost))continue;
            bool found=false;
            for(int j=0;j<k&&!found;j++){
                bool same=true;
                for(int p=0;p<8;p++)same&=codes[8*i+p]==codes[8*t[j]+p];
                found|=same;
            }
            if(!found){score=cost;row=i;}
        }
        if(row<0)break;
        t[k]=row;num[mode]=k+1;
    }
}
