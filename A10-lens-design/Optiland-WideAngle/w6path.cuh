// Re-linearise after every finite material move, including the Jacobian
// of the d-line power transfer and the implicit physical pupil aim.
constexpr double ratio_path=1./128.;
KERNEL void subdiv(const Lens*current,const Lens*goal,int left,Lens*whole,Lens*tiny){
  int b=blockIdx.x;
  for(int i=0;i<2;i++){
    double frac=(i?ratio_path:1.)/left;
    Lens s=current[b];
    for(int j=0;j<NA;j++){
      int k=slot(j);
      auto start=material(s,k),target=material(goal[b],k);
      subst(s,k,lerpmat(start,target,frac));
    }
    double x[NZ];encode(s,x);chart(s,x);
    if(i)tiny[b]=s;else whole[b]=s;
  }
}
KERNEL void directional(double*r,double*c,const double*ru,const double*cu,const Quality*qu,int*fail){
  int b=blockIdx.x,t=threadIdx.x;
  int i=b*NS;
  if(qu[b].bad){if(!t)atomicAdd(&fail[b],1);return;}
  for(int k=t;k<NR;k+=blockDim.x){
    double v=r[i*NR+k];
    r[i*NR+k]=v+(ru[b*NR+k]-v)/ratio_path;
  }
  if(t<NC){
    double v=c[i*NC+t];
    c[i*NC+t]=v+(cu[b*NC+t]-v)/ratio_path;
  }
}
// Every candidate, including the direct arm, has reached the same material.
// Compare the exact nonlinear merit on that stage before committing.
KERNEL void selectmove(const Lens*whole,const Lens*choices,const Quality*base,const Quality*q,
                       const double*cb,const double*ct,const Step*steps,const int*fail,
                       Lens*current,double*log){
  int b=blockIdx.x,pick=-1;
  double best=1.e90;
  for(int k=-1;k<TRIALS;k++){
    int i=b*TRIALS+k;
    const auto &z=k<0?base[b]:q[i];
    if(z.bad||(k>=0&&fail[b]))continue;
    const double *c=k<0?cb+b*NC:ct+i*NC;
    double v=.5*z.v;
    for(int j=0;j<NC;j++){
      double m=fmax(steps[b*NUMD].mu[j],steps[b*NUMD+1].mu[j]);
      v+=fmax(5.e-5,1.45*m)*fmax(0.,-c[j]);
    }
    if(v<best){best=v;pick=k;}
  }
  current[b]=pick<0?whole[b]:choices[b*TRIALS+pick];
  const auto &p=pick<0?base[b]:q[b*TRIALS+pick];
  const auto &s=steps[NUMD*b+(pick<0?0:pick/NLS)];
  double *r=log+10*b;
  r[0]=base[b].v;r[1]=base[b].slack;r[2]=p.v;r[3]=p.slack;r[4]=pick;
  r[5]=s.mag;r[6]=s.primal;r[7]=s.duality;r[8]=s.stationarity;r[9]=fail[b];
}
