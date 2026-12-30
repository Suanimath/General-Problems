// Temporary hard chart restrictions. The first two spherical caps are
// represented by min(c_plus,c_minus), with precisely the original sign test.
// The two free positions carry a footprint and a curvature difference row.
struct S6Lock { double f,t,enable_f,enable_t; };

KERNEL void S6lock_setup(const S6Obs*base,const int*route,int arm,int phase,
                         int phases,S6Plan*plan,S6Lock*lock){
   int b=blockIdx.x;int k=route[b];const double*z=base[b].z;
   double a=(double)phase/(double)phases;
   double f=k==3?.24:k==4?.03:.052;
   double t=k==3?.59:k==4?.26:.093;
   double df=z[0],dt=100.*(z[19]-z[20]);
   lock[b]={df+a*fmax(0.,f-df),dt+a*fmax(0.,t-dt),
            double(arm&&k!=1),double(arm&&k!=0)};
   // Do not count the exchange twice. Only physical transport terms and
   // the optional E3 power guide can have a nonzero auxiliary weight.
   plan[b].terms[0].weight=plan[b].terms[1].weight=0.;
}

KERNEL void S6lock_apply(const S6Lock*lock,const S6Obs*obs,int stride,
                         double*C,Quality*quality){
   int i=blockIdx.x;const S6Lock &p=lock[i/stride];
   if(!p.enable_t&&!p.enable_f)return;
   double*c=C+i*NC;auto&y=quality[i];const double*z=obs[i].z;
   if(p.enable_f){c[0]=fmin(c[0],c[1]);c[1]=z[0]-p.f;}
   if(p.enable_t){c[2]=fmin(c[2],c[3]);c[3]=100.*(z[19]-z[20])-p.t;}
   y.slack=fmin(y.slack,fmin(c[1],c[3]));
}

// Reuse only the local Jacobian. The residual and all nonlinear slacks are
// recomputed at the actual accepted position, including failed ray tests.
// Update the right-hand side of the 29-var solve, keeping J^T J unchanged.
KERNEL void S6lock_correct(const double*res,const double*C,const Quality*Q,
                     const double*J,double*H,double*con,Quality*stencil,int*fail){
   int b=blockIdx.y,k=blockIdx.x,t=threadIdx.x;
   const double*j=J+(b*NZ+k)*NR;
   double y=0.;
   for(int i=t;i<NR;i+=blockDim.x)y=fma(j[i],res[b*NR+i],y);
   y=sumblock(y);
   if(t==0)H[b*NH+NZ*NZ+k]=-y;
   if(k==0){
      if(t<NC)con[b*NC*NS+t]=C[b*NC+t];
      if(!t){stencil[b*NS]=Q[b];if(Q[b].bad)fail[b]=1;}
   }
}

// Include the raw limiting row, proxy footprint crossings and the exact
// minimum center/edge distinction. A feasible model can still fail audit.
KERNEL void S6lock_diag(const S6Obs*obs,const double*C,const Quality*quality,
                         const S6Lock*p,double*diag){
   int b=blockIdx.x;const double*c=C+b*NC,*z=obs[b].z;
   int j=0;
   for(int k=1;k<NC;k++)if(c[k]<c[j])j=k;
   double d=100.*(z[19]-z[20]);
   double*w=diag+9*b;
   w[0]=j;w[1]=c[j];w[2]=z[0];w[3]=d;
   w[4]=p[b].enable_f?z[0]-p[b].f:0.;
   w[5]=p[b].enable_t?d-p[b].t:0.;
   w[6]=z[0]>0.;w[7]=z[1]>0.;w[8]=feasible(quality[b]);
}
