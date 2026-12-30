// For proposal generation only. Roots at finite bracket boundaries, nearly
// multiple roots, and unresolved intervals do not justify optical exclusions.
template<int N> D5 int scan5(const double*p,double lo,double hi,double*r){
    if constexpr(N==1){
        if(!(p[1]!=0.))return 0;
        double a=-p[0]/p[1];
        if(!(a>lo&&a<hi))return 0;
        r[0]=a;return 1;
    }else{
        double pp[N],crit[N];
        for(int j=0;j<N;j++)pp[j]=(j+1)*p[j+1];
        int n=scan5<N-1>(pp,lo,hi,crit);
        int count=0;double a=lo,fa=d5val<N>(p,a);
        for(int j=0;j<=n&&count<N;j++){
            double b=j==n?hi:crit[j],fb=d5val<N>(p,b);
            if((fa<0.&&fb>0.)||(fa>0.&&fb<0.)){
                double l=a,h=b;
                for(int it=0;it<48;it++){
                    double m=(l+h)*.5,fc=d5val<N>(p,m);
                    if((fc<0.)==(fa<0.) && fc!=0.)l=m;else h=m;
                }
                double mid=.5*(l+h);
                double slope=d5val<N-1>(pp,mid);
                if(slope!=0.){
                    double t=mid-d5val<N>(p,mid)/slope;
                    if(t>=l&&t<=h)mid=t;
                }
                r[count++]=mid;
            }else if(fb==0.&&b<hi)r[count++]=b;
            a=b;fa=fb;
        }
        return count;
    }
}
