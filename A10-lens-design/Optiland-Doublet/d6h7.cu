// Each of 8 cohorts is a Cartesian glass domain at one physical anchor.
// Both arms use the same ABCD warm start and real F/C residual model.
// Build a nontrivial shortlist, reserving half for simultaneous replacements.
extern "C" __global__ void h7pairs(int n,int dim,const int *choices,
   const double *cat,const double *state,const double *glass,double *err){
    int a=blockIdx.y,h=a/2,i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=dim*dim)return;
    const int *sel=choices+2*a*dim;
    int x=sel[i/dim],y=sel[dim+i%dim];
    double v=1.e90;
    if(i&&x>=0&&x<n&&y>=0&&y<n&&x!=y)
        v=key6(state+8*h,glass+6*h,cat+3*x,cat+3*y);
    err[a*dim*dim+i]=v;
}
extern "C" __global__ void h7select(int dim,int L,const int *choices,const double *cat,
   const double *state,const double *glass,const double *start,double *err,
   int *pairs,double *X,double *audit,int *bad){
    int a=blockIdx.x,h=a/2;
    const int *sel=choices+2*a*dim;
    const double *s=state+8*h,*g=glass+6*h;
    for(int j=0;j<L;j++){
        int i=-1;double v=1.e89;
        for(int t=1;t<dim*dim;t++){
            bool both=t/dim!=0&&t%dim!=0;
            if(j<L/2&&!both)continue;
            double cost=err[a*dim*dim+t];
            if(cost<v){v=cost;i=t;}
        }
        if(i<0){atomicAdd(bad,1);return;}
        int k=a*L+j,p=sel[i/dim],q=sel[dim+i%dim];
        pairs[2*k]=p;pairs[2*k+1]=q;
        err[a*dim*dim+i]=1.e90;
        double dest[6],close=0.,*z=X+9*k;
        for(int t=0;t<3;t++){dest[t]=cat[3*p+t];dest[3+t]=cat[3*q+t];}
        for(int t=0;t<9;t++)z[t]=start[9*h+t];
        if(!exchange6(s,g,dest,0.,0.,1.,1.,z,close)){atomicAdd(bad,1);return;}
        z[8]=.99999998;
        audit[3*k]=v;audit[3*k+1]=close;audit[3*k+2]=i;
    }
}
