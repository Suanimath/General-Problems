// Directed polynomial arithmetic on a three dimensional cube.
// If eta = max_i |t_i|<=1, then value = sum a[k] t^k + delta
// with |delta|<=error*eta^(K+1). The coefficient table is graded.
constexpr int NS=(K+1)*(K+2)*(K+3)/6;
constexpr int NP=(K+1)*(K+2)*(K+3)*(K+4)*(K+5)*(K+6)/720;
int powers[NS][3],deg[NS],split_at[NS+1],left_idx[NP],right_idx[NP];
int column[3];

void tables(){
    int n=0,idx[K+1][K+1][K+1];
    for(int h=0;h<=K;h++)
        for(int i=h;i>=0;i--)for(int j=h-i;j>=0;j--){
            int k=h-i-j;
            powers[n][0]=i;powers[n][1]=j;powers[n][2]=k;
            idx[i][j][k]=n;deg[n]=h;
            if(h==1)column[i?0:(j?1:2)]=n;
            n++;
        }
    if(n!=NS)throw Invalid{};
    int count=0;
    for(int s=0;s<NS;s++){
        int a=powers[s][0],b=powers[s][1],c=powers[s][2];
        split_at[s]=count;
        for(int i=0;i<=a;i++)for(int j=0;j<=b;j++)for(int k=0;k<=c;k++){
            left_idx[count]=idx[i][j][k];right_idx[count]=idx[a-i][b-j][c-k];count++;
        }
    }
    split_at[n]=count;
    if(count!=NP)throw Invalid{};
}
inline double rounded_sum(double a,double b){return hi(a+b);}
inline double rounded_product(double a,double b){return hi(a*b);}
struct J {
    I a[NS];
    double err;
    J(I v=0.):err(0.){a[0]=v;}
    I span() const {
        double t=err;
        for(int i=1;i<NS;i++)t=rounded_sum(t,a[i].mag());
        return a[0]+I(-t,t);
    }
    double size(int low=0)const{
        double b=0.;
        for(int i=low;i<NS;i++)b=rounded_sum(b,a[i].mag());
        return b;
    }
};
J operator+(const J& x,const J& y){
    J r;for(int i=0;i<NS;i++)r.a[i]=x.a[i]+y.a[i];
    r.err=rounded_sum(x.err,y.err);return r;
}
J operator-(const J& x,const J& y){
    J r;for(int i=0;i<NS;i++)r.a[i]=x.a[i]-y.a[i];
    r.err=rounded_sum(x.err,y.err);return r;
}
J operator*(I x,const J& y){
    J r;for(int i=0;i<NS;i++)r.a[i]=x*y.a[i];
    r.err=rounded_product(x.mag(),y.err);return r;
}
J operator*(const J& x,I y){return y*x;}
double tail(const J& x,const J& y){
    // Sum of products of homogeneous norms beyond degree K.
    double a[K+1]={},b[K+1]={};
    for(int i=1;i<NS;i++){
        int s=deg[i];a[s]=rounded_sum(a[s],x.a[i].mag());b[s]=rounded_sum(b[s],y.a[i].mag());
    }
    double r=0.,t=0.;
    for(int i=1;i<=K;i++){
        t=rounded_sum(t,b[K+1-i]);r=rounded_sum(r,rounded_product(a[i],t));
    }
    r=rounded_sum(r,rounded_product(x.err,rounded_sum(y.size(),y.err)));
    r=rounded_sum(r,rounded_product(y.err,x.size()));
    return r;
}
I conv(const J& x,const J& y,int first,int last){
    I w;
    for(int i=first;i<last;i++)w=w+x.a[left_idx[i]]*y.a[right_idx[i]];
    return w;
}
J operator*(const J& x,const J& y){
    J r;
    for(int k=0;k<NS;k++)r.a[k]=conv(x,y,split_at[k],split_at[k+1]);
    r.err=tail(x,y);return r;
}
J inv(const J& x){
    J r(inv(x.a[0]));
    // Nonzero orders in x first. The product x*r then has no
    // nonconstant terms through order K.
    for(int k=1;k<NS;k++)r.a[k]=-r.a[0]*conv(x,r,split_at[k]+1,split_at[k+1]);
    double scale=inv(x.span()).mag();
    r.err=rounded_product(tail(x,r),scale);
    return r;
}
J root(const J& x){
    J r(root(x.a[0]));I d=inv(I(2.)*r.a[0]);
    for(int k=1;k<NS;k++){
        I w=conv(r,r,split_at[k]+1,split_at[k+1]-1);
        r.a[k]=d*(x.a[k]-w);
    }
    I divisor=root(x.span())+r.span();
    if(divisor.a<=0.)throw Invalid{};
    r.err=hi(rounded_sum(x.err,tail(r,r))/divisor.a);
    return r;
}
J operator/(const J& x,const J& y){return x*inv(y);}
J variable(I center,int k,const double*frame){
    J r(center);
    for(int i=0;i<3;i++)r.a[column[i]]=I(frame[k*3+i])*I(widths[i]);
    return r;
}

