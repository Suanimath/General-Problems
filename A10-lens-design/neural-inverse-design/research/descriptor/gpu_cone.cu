// One warp per preselected material tuple. Compressed nonnegative
// multipliers: t = V^T lambda, b = eta^T lambda. No per-pair dense Gram.
#define DEV __device__ __forceinline__
#define ALL 0xffffffff
DEV double total(double x){
    for(int k=16;k;k>>=1)x+=__shfl_down_sync(ALL,x,k);
    return __shfl_sync(ALL,x,0);
}
DEV double energy(double a,double f,double b,double h,double x,double y,double d){
    return 2.*(a*b+f*h)-a*a*x-2.*a*f*y-f*f*d;
}
extern "C" __global__ void cone_bound(const double *V,const double *etaL,const double *etaR,
        const double *pL,const double *pR,const double *warm,const int *indices,
        const double *scores,int count,int width,int rows,int dim,int steps,int refine,double *out){
    int thread=blockIdx.x*blockDim.x+threadIdx.x;
    int lane=thread&31,r=thread>>5;
    if(r>=count)return;
    int id=indices[r],i=id/width,j=id%width;
    double t=(lane<dim)?warm[lane]:0.;
    double b=pL[i]+pR[j],norm=total(t*t);
    // Include the null multiplier and the original price scaled optimally.
    double mult=norm>0. ? fmin(64.,fmax(0.,b/norm)) : 0.;
    t*=mult;b*=mult;
    norm=total(t*t);
    double *o=out+r*(steps+1);
    if(!lane)o[0]=scores[r]+fmax(0.,2.*b-norm);
    for(int pass=0;pass<steps;++pass){
        double peak=-1./0.,h=0.,c=0.;
        int best=rows;
        for(int start=0;start<rows;start+=32){
            int k=start+lane;
            double s=0.;
            for(int a=0;a<dim;++a){
                double x=__shfl_sync(ALL,t,a);
                if(k<rows)s+=V[a*rows+k]*x;
            }
            if(k<rows){
                double e=etaL[i*rows+k]+etaR[j*rows+k];
                double gap=e-s;
                if(gap>peak){peak=gap;best=k;h=e;c=s;}
            }
        }
        for(int l=16;l;l>>=1){
            double p=__shfl_down_sync(ALL,peak,l);
            int k=__shfl_down_sync(ALL,best,l);
            double e=__shfl_down_sync(ALL,h,l),s=__shfl_down_sync(ALL,c,l);
            if(p>peak || (p==peak && k<best)){peak=p;best=k;h=e;c=s;}
        }
        peak=__shfl_sync(ALL,peak,0);best=__shfl_sync(ALL,best,0);
        h=__shfl_sync(ALL,h,0);c=__shfl_sync(ALL,c,0);
        double w=(lane<dim)?V[lane*rows+best]:0.;
        double d=total(w*w);
        // Adding the positive dual coordinate always gives a lower bound.
        double a=1.,f=fmax(0.,peak)/d;
        if(refine){
            double bestval=energy(a,f,b,h,norm,c,d);
            double v=fmax(h/d,0.);
            if(v*h>bestval){a=0.;f=v;bestval=v*h;}
            double det=norm*d-c*c;
            if(det>1.e-10*norm*d){
                double alpha=(b*d-h*c)/det,beta=(h*norm-b*c)/det;
                if(alpha>=0. && alpha<=8. && beta>=0. &&
                   energy(alpha,beta,b,h,norm,c,d)>bestval){a=alpha;f=beta;}
            }
        }
        t=a*t+f*w;
        b=a*b+f*h;
        norm=total(t*t);
        // Enforce b >= ||t||^2 needed for the convergence bound even
        // after a restricted or ill-conditioned two-variable solve.
        if(refine){
            double scal=norm>0.? fmax(0.,fmin(64.,b/norm)):0.;
            t*=scal;b*=scal;
            norm=total(t*t);
        }
        if(!lane)o[pass+1]=fmax(o[pass],scores[r]+2.*b-norm);
    }
}

