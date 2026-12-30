// Directions in the exact same 6-coordinate lift as wmChain.
// First chord to another structure, next the nearest valid catalogue
// substitutions with genuinely different orientations. Complete with axes.
KERNEL void railBasis(const Lens*ref,const Lens*end,const Glass*catalog,int n,int rank,
                      const int*valid,double*mat,int*indices,double*steps,int*fail){
    int i=blockIdx.x,k=slot(i),t=threadIdx.x;
    __shared__ double q0[6],q1[6],base[6][6],candidate[128][6],scale[128];
    __shared__ int pick[128];
    if(!t){
       coords(material(*ref,k),q0);coords(material(*end,k),q1);
    }
    __syncthreads();
    for(int a=0;a<rank;a++){
        double best=1.e60,saved[6]={};
        int select=-2;
        for(int j=t;j<n+7;j+=128){
            double v[6],key;
            if(j==0)for(int h=0;h<6;h++)v[h]=q1[h]-q0[h];
            if(j>0&&j<=n){
                if(!valid[j-1])continue;
                coords(catalog[j-1],v);
                for(int h=0;h<6;h++)v[h]-=q0[h];
            }
            if(j>n)for(int h=0;h<6;h++)v[h]=(h==j-n-1)?1.:0.;
            double norm=waDot(v,v);
            if(!(norm>1.e-16))continue;
            for(int rep=0;rep<2;rep++)for(int s=0;s<a;s++){
                double dot=waDot(v,base[s]);
                for(int h=0;h<6;h++)v[h]-=dot*base[s][h];
            }
            double b=waDot(v,v);
            if(!(b>norm*(j>n?1.e-10:.018)))continue;
            key=j==0?-1.:j>n?1.e8/b:norm*(norm/b);
            if(key>=best)continue;
            best=key;select=j-1;
            for(int h=0;h<6;h++)saved[h]=v[h]/sqrt(b);
        }
        pick[t]=select;scale[t]=best;for(int h=0;h<6;h++)candidate[t][h]=saved[h];
        __syncthreads();
        for(int b=64;b;b>>=1){
           if(t<b&&scale[t+b]<scale[t]){
               scale[t]=scale[t+b];pick[t]=pick[t+b];
               for(int h=0;h<6;h++)candidate[t][h]=candidate[t+b][h];
           }
           __syncthreads();
        }
        if(!t){
            int r=i*rank+a;
            indices[r]=pick[0];steps[r]=scale[0];
            if(pick[0]==-2)atomicAdd(fail,1);
            for(int h=0;h<6;h++){
                base[a][h]=candidate[0][h];
                mat[r*48+6*k+h]=base[a][h];
            }
        }
        __syncthreads();
    }
}
KERNEL void railMove(const Lens*ref,const double*u,double size,Lens*trial,double*step){
    if(threadIdx.x)return;
    int i=blockIdx.x/2;const double*v=u+i*WPN;
    double x=0.;
    for(int k=0;k<WPN;k++)x=fmax(x,fabs(v[k])/wmStep(k,1.));
    double h=size/fmax(1.,x);
    if(blockIdx.x&1)h=-h;else step[i]=h;
    Lens s=*ref;
    for(int k=0;k<8;k++){
        const double*b=v+NZ+6*k;
        if(waDot(b,b)>0.){
            double d[6];coords(material(*ref,k),d);
            for(int j=0;j<6;j++)d[j]+=h*b[j];
            subst(s,k,raw(d));
        }
    }
    double z[NZ];encode(s,z);
    for(int j=0;j<NZ;j++)z[j]+=h*v[j];
    chart(s,z);trial[blockIdx.x]=s;
}
KERNEL void railTest(const Lens*ref,const Glass*cat,int grey,int*bad){
    if(threadIdx.x)return;
    for(int k=0;k<8;k++){
        if(k==0||k==2||k==7){
            if(!waSame(material(*ref,k),cat[grey]))atomicAdd(bad,1);
        }
    }
}

