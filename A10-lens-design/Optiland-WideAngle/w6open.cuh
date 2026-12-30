// Factor the shared E3 to E4 power K into two separated interfaces.
// T(v') F(q) T(g) F(p) T(u') = T(v) F(K) T(u) when
// q=(K-p)/(1-g*p), u'=u-g*q/K and v'=v-g*p/K.
// For very low K the same-power branch can also keep the old thicknesses.
KERNEL void split34(const Lens*raw,const double*curves,int per,int abc,Lens*out,double*diagnostic){
    int i=blockIdx.x,k=i%per,b=i/per;
    const Lens&L=raw[b];Lens&U=out[i];U=L;
    double n=L.n[7],m=L.n[10],K=(m-n)*L.a[5];
    double c=curves[k],p=(1.-n)*c;
    double r=fmax(1.,fmin(6.1,.999954/fabs(L.a[5])));
    double g=.00060,e=0.,q=0.;
    // Estimate the mechanical edge at the old limiting cap. Subsequent
    // iterations explicitly use both recomputed semi-diameters.
    for(int j=0;j<15;j++){
      q=(K-p)/(1.-g*p);e=q/(m-1.);
      g=fmax(.00060,.00060+sag(c,r)-sag(e,r));
    }
    q=(K-p)/(1.-g*p);e=q/(m-1.);
    double u0=L.a[20]/n,v0=L.a[22]/m,u=u0,v=v0;
    if(abc&&fabs(K)>1.e-12){u-=g*q/K;v-=g*p/K;}
    U.a[5]=c;U.a[6]=e;U.a[21]=g;
    U.a[20]=u*n;U.a[22]=v*m;
    double x[NZ];encode(U,x);chart(U,x);
    double A=1.-g*p-v*K,D=1.-g*q-u*K;
    double B=g+u*(1.-g*p)+v*(1.-g*q-u*K);
    double* d=diagnostic+9*i;
    d[0]=c;d[1]=e;d[2]=g;d[3]=u*n;d[4]=v*m;
    d[5]=A-(1.-v0*K);d[6]=B-(u0+v0-v0*K*u0);
    d[7]=K-(p+q-g*p*q);d[8]=D-(1.-u0*K);
}
KERNEL void splitpick(const Lens*trial,const Quality*Q,int per,int picks,Lens*out,double*indices){
  int b=blockIdx.x;
  // Interlace for coverage of admissible bends without sorting on the host.
  for(int j=0;j<picks;j++){
    int id=-1;double best=1.e90;
    for(int t=j;t<per;t+=picks){
      int k=b*per+t;const auto &q=Q[k];
      double z=q.v+.03*fmax(-q.slack,0.);
      if(!q.bad&&z<best){id=k;best=z;}
    }
    indices[b*picks+j]=id;
    out[b*picks+j]=trial[id<0?b*per+j:id];
  }
}
