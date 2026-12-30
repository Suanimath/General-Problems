// All energy, minimum, replay and Hamming decisions execute on device.
// Features are actual catalogue spectra re-scaled to the anchor's d-power.
// This is an extra nomination signal, not a replacement for retracing.
DEV double chGap(int k,int pair,const double*base,const double*g,int j) {
    int a=pair==2?1:0,b=pair==1?1:2;
    return (g[3*j+a]-g[3*j+b])*((base[25+3*k]-1.)/(g[3*j+1]-1.));
}
DEV double chCol(int k,const double*base,const double*g,int j,const double*split){
    return chGap(k,0,base,g,j)*split[k]/(base[24+3*k]-base[26+3*k]);
}
DEV double chK(const double*gram,int pair,int i,int j){
    double x=0.;
    for(int f=0;f<5;f++)x+=gram[((pair*5+f)*6+i)*6+j];
    return x/45.;
}
KERNEL void chTables(const double*base,const double*g,const int*ids,I width,
    const double*gram,const double*split,const double*orig,I need,double chroma,double astig,double*full){
    int h=blockIdx.x,k=h/6,l=h%6,n=width;
    for(int i=threadIdx.x;i<n*n;i+=128){
        int m=ids[k*n+i/n],j=ids[l*n+i%n];
        double a=0.,b=chCol(k,base,g,m,split)*chCol(l,base,g,j,split);
        for(int u=0;u<3;u++)
           a=fma(chGap(k,u,base,g,m)*chGap(l,u,base,g,j),chK(gram,u,k,l),a);
        const int p=h*n*n+i;
        double cost=orig[p]+(k==l?1.:2.)*(chroma*a+astig*b);
        if(k==l&&(need&(1<<k))&&(i/n==0))cost=1.e48;
        full[p]=cost;
    }
}
KERNEL void chReplay(const double*base,const double*v,const double*g,const int*goal,const double*Q,
    const double*gram,const double*split,const double*cost,double chroma,double astig,double*out){
    int b=blockIdx.x;if(threadIdx.x)return;
    goal+=6*b;out+=7*b;
    double x[19]={1.},val=0.,a=0.,dz=0.;
    int changes=0,mask=0;
    for(int j=0;j<6;j++){
        bool change=false;
        for(int l=0;l<3;l++){
            int p=j*3+l;
            x[p+1]=g[3*goal[j]+l]-v[24+p];
            change|=g[3*goal[j]+l]!=base[24+p];
        }
        changes+=change;mask|=change<<j;
        dz+=chCol(j,base,g,goal[j],split);
        for(int u=0;u<3;u++)for(int k=0;k<6;k++)
            a=fma(chGap(j,u,base,g,goal[j])*chGap(k,u,base,g,goal[k]),chK(gram,u,j,k),a);
    }
    for(int i=0;i<19;i++)val=fma(x[i],cd19(Q+i*19,x),val);
    out[0]=val/625.;out[1]=a;out[2]=dz;out[3]=cost[b]/625.;
    out[4]=fabs(cost[b]-(val+chroma*a+astig*dz*dz));out[5]=changes;out[6]=mask;
}
