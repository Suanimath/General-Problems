// Conditional discrete response with real glass IDs. Index zero in
// each packed domain denotes the same spectrum as the archived reference.
// The model anchor v may differ from the catalogue reference.
KERNEL void treeMap(const double*v,const double*base,const double*g,
                   const int*use,int n,const int*order,double span,
                   int cap,int*ids,double*delta,int*dims){
    int i=blockIdx.x,k=order[i],start=i*(n+1),p=1;
    ids[start]=-1;
    for(int j=0;j<n;j++)if(use[j]){
        double d[3],r[3];
        for(int t=0;t<3;t++){
           d[t]=g[3*j+t]-v[24+3*k+t];
           r[t]=g[3*j+t]-base[24+3*k+t];
        }
        bool same=r[0]==0.&&r[1]==0.&&r[2]==0.;
        if(!same&&(matdist(d)>span*span||p>=cap))continue;
        int h=start+(same?0:p++);
        ids[h]=j;
        for(int t=0;t<3;t++)delta[3*h+t]=d[t];
    }
    dims[i]=ids[start]<0?0:p;
}
KERNEL void treeTables(int pitch,const int*order,const double*d,const double*Q,
                     int m,int stride,const int*n,const int*off,double*edges,double*u){
    int t=blockIdx.x*blockDim.x+threadIdx.x,p=blockIdx.z,i=p/m,j=p%m,x=blockIdx.y;
    if(i>j||x>=n[i])return;
    int h=1+3*order[i];
    const double*a=d+3*(i*pitch+x);
    if(i==j){
        if(!t)u[i*stride+x]=(i?0.:Q[0])+2.*cd3(Q+h,a)+cq3(Q+h*CS+h,a);
    }else if(t<n[j]){
        int f=1+3*order[j];const double*b=d+3*(j*pitch+t);
        double v=0.;
        for(int k=0;k<3;k++)v=fma(a[k],cd3(Q+(h+k)*CS+f,b),v);
        edges[off[p]+n[j]*x+t]=edges[off[j*m+i]+n[i]*t+x]=2.*v;
    }
}
// A direct three-colour query, separate from all pairwise tables.
DEV double treeDirect(const double*Q,int pitch,const int*order,const double*d,const int*idx){
    double y[CS]={};y[0]=1.;
    for(int i=0;i<6;i++)for(int t=0;t<3;t++)
       y[3*order[i]+1+t]=d[3*(i*pitch+idx[i])+t];
    double v=0.;
    for(int j=0;j<CS;j++)v=fma(y[j],cd19(Q+j*CS,y),v);
    return v;
}
KERNEL void treeCheck(int pitch,const int*order,const int*ids,const double*d,const double*Q,
                const int*n,int must,int low,int high,int M,const int*paths,
                const double*expect,int*out,double*score,int brute){
    int b=blockDim.x*blockIdx.x+threadIdx.x;if(b>=M)return;
    int x[6],w=b,bit=0;
    for(int i=0;i<6;i++){
        x[i]=brute?w%n[i]:paths[6*b+i];w/=n[i];
        if(x[i])bit|=(1<<i);
        if(!brute)out[6*b+order[i]]=ids[i*pitch+x[i]];
    }
    int c=__popc(bit);
    double v=treeDirect(Q,pitch,order,d,x);
    if(brute)score[b]=(c>=low&&c<=high&&(bit&must)==must)?v:1.e45;
    else{
        score[b*4]=v/625.;score[b*4+1]=fabs(v-expect[b]);score[b*4+2]=c;
        score[b*4+3]=int(c<low||c>high||(bit&must)!=must);
    }
}
KERNEL void treeSpread(const int*proposals,int rows,int take,int delta,int*chosen,int*count){
    int p=0;
    for(int i=0;i<rows&&p<take;i++){
        bool good=true;
        for(int j=0;j<p;j++){
            int k=chosen[j],dist=0;
            for(int t=0;t<6;t++)dist+=proposals[6*i+t]!=proposals[6*k+t];
            if(dist<delta){good=false;break;}
        }
        if(good)chosen[p++]=i;
    }
    // Preserve the prescribed verification quota if too few mutually
    // distinct tuples exist at this spacing. Log the pre-fallback count.
    count[0]=p;
    for(int i=0;i<rows&&p<take;i++){
        bool used=false;for(int j=0;j<p;j++)used|=chosen[j]==i;
        if(!used)chosen[p++]=i;
    }
    count[1]=p;
}
