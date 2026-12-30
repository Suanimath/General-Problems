// Shared catalogue work is charged to the paired experiment. Only pairs
// with an actual start in BOTH charts enter optimization.
DHK void referenceDH(const double*S,const double*G,DHRef*ref,double*out,int*bad){
    double a[16]={},b[16]={};
    referenceFull6B(S,G,ref,a,bad);
    referenceCenter6B(S,G,ref,b,bad);
    const int k=8*blockIdx.x;
    out[k]=a[k+3];out[k+1]=b[k+3];
    out[k+2]=a[k+5];out[k+3]=b[k+5];
    out[k+4]=fmax(a[k+4],b[k+4]);
    out[k+5]=fmax(a[k+6],b[k+6]);
    out[k+6]=fmin(a[k+2],b[k+2]);out[k+7]=a[k+7];
}
struct PairInverse6B {
    DHGeometry full;
    DHCenter6B centre;
    bool use_centre;
    double A;
    DHD int solve(const DHRef& b,const double* base,const double* g,int family,int arm){
        use_centre=(MODE6B==2)||(MODE6B==1&&arm);
        double offset=MODE6B==0&&!arm?0.:BRANCH_SHIFT;
        if(use_centre){
            centre.keep_reference=(MODE6B==2&&!arm);
            return centre.construct(b,base,g,family,offset,BRANCH_BIAS);
        }
        return full.construct(b,base,g,family,offset,BRANCH_BIAS);
    }
    DHD bool recover(int i,const DHRef& b,const double* g,double*S,double&df,double&dp){
        bool ok=use_centre?centre.recover(i,b,g,S,df,dp):full.recover(i,b,g,S,df,dp);
        if(ok)A=use_centre?centre.A:full.A;
        return ok;
    }
};
DHD double rank6B(const DHRef&r,const double*base,const double*g,int fam,int arm,int&root,int*c){
    PairInverse6B h;
    int n=h.solve(r,base,g,fam,arm);c[0]=n;
    double best=1.e60;root=-1;
    for(int w=0;w<n;w++){
        double S[10],df,dp,finite,parax,fc;int slot;
        if(!h.recover(w,r,g,S,df,dp))continue;
        c[1]++;
        if(!meritDH(S,g,r,finite,parax,fc,c[2],slot))continue;
        c[3]++;
        if(finite<best){best=finite;root=w;}
    }
    c[4]=(root>=0);
    return best;
}
DHK void enumerateDH(int n,int start,int count,int id,const double*cat,const int*use,
               const double*state,const double*base,const DHRef*ref,
               double*cost,int*roots,int*ledger){
    const int k=threadIdx.x+blockDim.x*blockIdx.x;
    if(k>=count)return;
    int pair=start+k,i=pair/n,j=pair%n,nt=n*n;
    cost[pair]=cost[nt+pair]=1.e60;
    roots[pair]=roots[nt+pair]=-1;
    if(!use[i]||!use[j])return;
    int b=id/2,fam=id%2;
    double g[6];for(int t=0;t<3;t++){g[t]=cat[i*3+t];g[3+t]=cat[j*3+t];}
    int c[HD_LEDGER]={};c[0]=1;
    if(equalDH(g,base)||equalDH(g,base+6))c[1]=1;
    else{
        int x,y;
        double a=rank6B(ref[b],base+6*b,g,fam,0,x,c+2);
        double d=rank6B(ref[b],base+6*b,g,fam,1,y,c+7);
        if(x>=0&&y>=0){
            // A single symmetric ordering, with deterministic tie breaking.
            cost[pair]=cost[nt+pair]=.5*(a+d);
            roots[pair]=x;roots[nt+pair]=y;
            c[12]=1;c[13]=(vd6(g)>vd6(g+3));c[16]=d<a;c[17]=a<d;
        }else{c[14]=x>=0;c[15]=y>=0;}
    }
    for(int t=0;t<HD_LEDGER;t++)if(c[t])atomicAdd(ledger+id*HD_LEDGER+t,c[t]);
}
// Stage diagnostics use the solver screen, not a validation score.
// Compare only finite, feasible mates. Count one-sided failures.
DHK void compareDH(int L,const int*I,const double*A,const double*cost,const int*status,
                    double*report,int*bad){
    int h=blockIdx.x;
    double*r=report+h*10;
    for(int j=0;j<10;j++)r[j]=0.;
    for(int k=0;k<L;k++){
        int i=2*h*L+k,j=i+L;
        if(I[2*i]!=I[2*j]||I[2*i+1]!=I[2*j+1]){atomicAdd(bad,1);continue;}
        const double *a=A+32*i,*b=A+32*j;
        bool x=status[i]>0&&cost[i]<1.e10&&a[27]>=0.&&isfinite(a[26]);
        bool y=status[j]>0&&cost[j]<1.e10&&b[27]>=0.&&isfinite(b[26]);
        r[0]+=1.;r[1]+=x;r[2]+=y;r[3]+=x&&!y;r[4]+=y&&!x;
        if(!(x&&y))continue;
        double diff=b[26]-a[26];
        r[5]+=1.;r[6]+=diff<-1.e-9;r[7]+=diff>1.e-9;
        r[8]+=fabs(diff)<=1.e-9;r[9]+=diff;
    }
}
