// Extra read-only view of W6 Data for screening in-memory substitutions.
// No placeholder pupil or fictitious diffraction score on a failed geometry.
static_assert(M==17 && sizeof(Row)==18*sizeof(double) &&
              sizeof(Input)==(4+18*17)*sizeof(double),"W6 row layout changed");
extern "C" __global__ void geometry_only(const Data* d,double* a) {
    if(threadIdx.x)return;
    const Config& l=d->l;
    const Stats& r=d->stats;
    double m=BIG;
    for(int i=0;i<l.m;i++)if(i!=l.s)m=fmin(m,l.rad[i]-r.height[i]);
    a[0]=d->bad==0; a[1]=d->mech[0]; a[2]=r.invalid==0.;
    a[3]=m>=-1.e-9&&l.rad[l.s]-r.height[l.s]>=-1.e-9;
    a[4]=fabs(d->dist[0])<=.02&&fabs(d->dist[2])<=.02;
    a[5]=l.ef; a[6]=l.fn; a[7]=d->dist[2]; a[8]=m; a[9]=r.invalid;
    a[10]=r.total; a[11]=d->mech[9]; a[12]=d->mech[11];
    a[13]=d->mech[14]; a[14]=r.walk;
}
