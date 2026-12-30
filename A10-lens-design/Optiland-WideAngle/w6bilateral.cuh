// Eikonal lengths and the finite two-index symplectic concomitant.
// All entries refer to the same pair of launch coordinates. No refocusing.
struct BWray{
    double y,v,h[8],k[8],u[8];
    DEV void run(const Lens&x,int guide,int w){
        y=guide?-x.a[36]/x.a[35]*.57735026918962576451:x.a[32]/x.a[35];
        v=guide?.57735026918962576451:0.;
        for(int j=0;j<8;j++){
            double n=x.n[3*j+w];
            h[j]=y;
            v-=y*(n-1.)*x.a[2*j];
            u[j]=v/n;
            y+=x.a[16+2*j]*u[j];
            k[j]=y;
            v+=y*(n-1.)*x.a[2*j+1];
            y+=x.a[17+2*j]*v;
        }
    }
    DEV double J(const BWray&q)const{return y*q.v-v*q.y;}
    DEV double gram(const Lens&x,const BWray&q,int j)const{
        return x.a[2*j+1]*k[j]*q.k[j]-x.a[2*j]*h[j]*q.h[j]+x.a[16+2*j]*u[j]*q.u[j];
    }
};
KERNEL void bilateral(const Lens*src,double*report,double*check){
    int j=threadIdx.x,b=blockIdx.x;
    if(j>=4)return;
    const Lens&x=src[b];
    BWray l,d;
    l.run(x,j>>1,1);d.run(x,j&1,1);
    double*diag=check+(4*b+j)*8;
    for(int w=0;w<3;w++){
        BWray r;r.run(x,j&1,w);
        double total=0.,first=0.,a=0.;
        for(int i=0;i<8;i++){
            double H=l.gram(x,r,i),K=l.gram(x,d,i),dn=x.n[3*i+w]-x.n[3*i+1];
            double q=dn*H,k=dn*K,u=x.al[3*i+w]*K;
            double*p=report+((b*4+j)*9+i)*12+4*w;
            p[0]=H;p[1]=q;p[2]=k;p[3]=u;
            total+=q;first+=k;a+=u;
        }
        double*p=report+((b*4+j)*9+8)*12+4*w;
        p[0]=l.J(r)-l.J(d);p[1]=total;p[2]=first;p[3]=a;
        diag[w]=p[0]-total;
        diag[w+3]=r.y-d.y;
    }
    diag[6]=l.y;
    diag[7]=l.v;
}
