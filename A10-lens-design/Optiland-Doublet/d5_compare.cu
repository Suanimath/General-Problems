// Point and box regression. The actual Cartesian computation is separate.
extern "C" __global__ void inspect5(const double*tab,const double*boxes,int N,const double*ds,
                                 const double*rays,int nr,double*data,int*status){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=N*nr)return;
    int j=i/nr;
    Gap r;r.init(boxes+12*j,tab);r.modes();AxisBox f;f.init(r);
    const double *a=rays+17*(i%nr);
    GField g;
    int ok=g.through3(r,f,a,int(a[14]));
    if(ok==1)ok=g.through4(r,loadI(ds+2*j));
    status[i]=ok;
    if(ok!=1)return;
    for(int d=0;d<2;d++){
        double *v=data+28*i+14*d;
        for(int l=0;l<6;l++)storeI(v+2*l,g.row[d].col[l]);
        storeI(v+12,g.row[d].err);
    }
}
