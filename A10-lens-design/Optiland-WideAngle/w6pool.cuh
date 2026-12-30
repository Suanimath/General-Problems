KERNEL void startpool(const Lens*base,const Glass*cat,const int*idx,Lens*state){
  int i=blockIdx.x;
  Lens&L=state[i];L=*base;
  for(int j=0;j<8;j++){
    Glass g=cat[idx[8*i+j]];
    subst(L,j,g);
  }
  double x[NZ];encode(L,x);chart(L,x);
}
