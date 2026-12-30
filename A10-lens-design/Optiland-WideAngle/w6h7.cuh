// The zero label is the incumbent. Interleave real shortlists across four
// different references, screening the same optical trust radius for both arms.
KERNEL void whPack(int n,const int *slots,const WAFeat *src,int forbidden,
                   double cutoff,int cap,const int *priority,const int *backup,
                   int *map,WAFeat *dst,int *dims,int *used){
    int i=blockIdx.x,j=slots[i],p=i*(n+1),m=1;
    map[p]=-1;dst[p]=WAFeat{};dst[p].valid=1.;
    used[i]=0;
    for(int u=0;u<96*8 && m<cap;u++){
        int target=u%4,rank=u/4;
        int k=rank<96 ? priority[(target*8+j)*96+rank]
                      : backup[(target*8+j)*96+rank-96];
        if(k<0||k>=n||(j==3&&k==forbidden))continue;
        const WAFeat &v=src[j*n+k];
        if(!v.valid||!(v.span<=cutoff*cutoff))continue;
        bool seen=false;
        for(int t=1;t<m;t++)seen|=map[p+t]==k;
        if(seen)continue;
        if(rank>=96)++used[i];
        map[p+m]=k;dst[p+m]=v;m++;
    }
    dims[i]=m;
}
