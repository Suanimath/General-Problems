// Discrete, catalogue-exact updates of a dense 18-coordinate joint energy.
// During the first sweep a backwards elimination of unassigned glasses
// gives a proposal. Subsequent sweeps use all cross terms in the true local Q.
__device__ double perturb(unsigned long long x){
    x+=0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    double u=(double)(((x^(x>>31))>>12)+1)*0x1.ffffffffffffep-53;
    return log(-log(u));
}
extern "C" __global__ void sweep(const double*glass,int M,const double*O,const double*Q,const double*proposal,
                    const int*order,const int*who,const int*which,int *config,double T,int tag,int seed,int first){
    int id=blockIdx.x,lane=threadIdx.x,a=who[id],w=which[id];
    __shared__ double state[19],H[19*3],lin[3],val[128],org[3];
    __shared__ int index[128];
    if(lane<18)state[lane]=first?0.:glass[config[id*6+lane/3]*3+lane%3]-O[a*18+lane];
    if(lane==18)state[18]=1.;
    __syncthreads();
    for(int j=0;j<6;j++){
        int pos=order[w*6+(tag%2?5-j:j)];
        if(lane<3){org[lane]=O[a*18+pos*3+lane];state[3*pos+lane]=0.;}
        if(lane<57)H[lane]=first?proposal[(w*6+j)*57+lane]:Q[a*361+pos*57+lane];
        __syncthreads();
        if(lane<3){
            double y=0.;
            for(int k=0;k<19;k++)y+=state[k]*H[19*lane+k];
            lin[lane]=2.*y;
        }
        __syncthreads();
        int r=3*pos;
        double best=1.e100;int kbest=-1;
        unsigned long long site=(((unsigned long long)seed*131071ULL+tag)*16777259ULL+id)*7ULL+pos;

        for(int i=lane;i<M;i+=128){
            double p=glass[3*i]-org[0],q=glass[3*i+1]-org[1],u=glass[3*i+2]-org[2];
            double e=p*(lin[0]+H[r]*p+2.*(H[r+1]*q+H[r+2]*u))+
                  q*(lin[1]+H[19+r+1]*q+2.*H[19+r+2]*u)+u*(lin[2]+H[38+r+2]*u);
            if(T>0.)e+=T*perturb(site*2003ULL+i);
            if(e<best){best=e;kbest=i;}
        }
        val[lane]=best;index[lane]=kbest;
        __syncthreads();
        for(int p=64;p;p>>=1){
            if(lane<p && val[lane+p]<val[lane]){val[lane]=val[lane+p];index[lane]=index[lane+p];}
            __syncthreads();
        }
        if(lane<3)state[r+lane]=glass[3*index[0]+lane]-org[lane];
        if(lane==0)config[id*6+pos]=index[0];
        __syncthreads();
    }
}

