// Isolate sign-changing roots using the Bernstein variation bound.
// The output is a numerical proposal. Zeros at the endpoints are checked
// separately by the caller. A narrow cluster counts as one proposal.
D5 double bezsign5(const double*p,int n,double t){
    if(t<=.5){
        double h=p[n],x=t/(1.-t),c=1.;
        for(int k=n-1;k>=0;k--){
            c=c*(k+1)/(n-k);
            h=h*x+p[k]*c;
        }
        return h;
    }
    double h=p[0],x=(1.-t)/t,c=1.;
    for(int k=1;k<=n;k++){
        c=c*(n+1-k)/k;
        h=h*x+p[k]*c;
    }
    return h;
}
D5 int bezroots5(const double*p,int n,double*out){
    double l[14],h[14],v[13];
    int used=1,nw=0;
    l[0]=0.;h[0]=1.;
    // Only a node having at least two sign variations is subdivided.
    // Splitting cannot increase their combined count in exact arithmetic.
    for(int it=0;used>0&&it<1024&&nw<n;it++){
        --used;double a=l[used],b=h[used];
        for(int j=0;j<=n;j++)v[j]=p[j];
        if(a>0.){
            for(int i=1;i<=n;i++)for(int j=0;j<=n-i;j++)
                v[j]=v[j]*(1.-a)+v[j+1]*a;
        }
        if(b<1.){
            double t=(b-a)/(1.-a);
            for(int i=1;i<=n;i++)for(int j=n;j>=i;j--)
                v[j]=v[j-1]*(1.-t)+v[j]*t;
        }
        int start=0,prev=0,changes=0;
        for(int j=0;j<=n;j++){
            int s=(v[j]>0.)-(v[j]<0.);
            if(!s)continue;
            if(!prev)start=s;else if(prev!=s)changes++;
            prev=s;
        }
        if(changes==0)continue;
        if(changes==1){
            double left=0.,right=1.;
            for(int k=0;k<44;k++){
                double t=.5*(left+right),fc=bezsign5(v,n,t);
                if((fc<0.)==(start<0)&&fc!=0.)left=t;else right=t;
            }
            out[nw++]=a+.5*(left+right)*(b-a);
        }else if(b-a<2.e-12||used>11){
            out[nw++]=.5*(a+b);
        }else{
            double mid=(a+b)*.5;
            if(bezsign5(v,n,.5)==0.)out[nw++]=mid;
            l[used]=mid;h[used]=b;used++;
            l[used]=a;h[used]=mid;used++;
        }
    }
    return nw;
}
