// Decode historical power-chart states entirely in device memory.
// Input rows are q4_core.pack(x, n), output is an R6 state for the same
// air-spaced lens normalised to the R6 focus and aperture controls.
// Raw spectral rows have no material labels and can never be exported.
extern "C" __global__ void arch6(const double*data,I j,double*out){
   const double*x=data+j*43;
   double A=1.,C=0.;
   for(int i=0;i<64;i++)out[i]=0.;
   for(int i=0;i<6;i++){
      double d=20./x[25+3*i],w=x[27+3*i]/1350.,v=x[26+3*i]/50.;
      out[24+3*i]=d+(d-1.)*(w+.7*v);
      out[25+3*i]=d;
      out[26+3*i]=d+(d-1.)*(w-.3*v);
      out[42+i]=-1.;
   }
   for(int i=0;i<12;i++){
      out[i]=x[i]*(i%2?-.65:.65);
      C-=.01*out[i]*A;
      if(i<11){
         out[12+i]=x[12+i]/(i%2?1.:1.65);
         A+=C*out[12+i];
      }
   }
   const double scale=-EF*C;
   out[23]=x[24]*scale;out[48]=.02;out[51]=2.;
}
extern "C" __global__ void arcstats(const double*z,const double*val,const double*raw,
                                 const double*A,double*stats){
    stats[0]=raw[0];stats[1]=val[1];stats[2]=val[1]/625.;stats[3]=sqrt(val[1]);
    stats[4]=val[2];stats[5]=val[3];
    stats[6]=stats[2]-raw[0];
    for(int i=0;i<40;i++)stats[7+i]=A[RC*i];
}

