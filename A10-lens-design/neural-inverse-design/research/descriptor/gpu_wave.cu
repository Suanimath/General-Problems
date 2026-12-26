// GPU entry points for the independent unit-direction/eikonal verifier.
// The common ray and ray-to-stop routines come from wave.cpp and aim.hpp.
extern "C" __global__ void reference(const double *z,int designs,double *info,int *err){
    int q=blockIdx.x*blockDim.x+threadIdx.x;
    if(q>=designs)return;
    const double *a=z+38*q;
    Ray r;
    int rc=run(a,0.,0.,r);
    if(rc){atomicMax(err,rc);return;}
    info[3*q]=r.y.v;  // common reference is the d-line chief
    info[3*q+1]=r.stop2;
    rc=run(a,0.,1.,r,true);
    if(rc){atomicMax(err,rc);return;}
    info[3*q+2]=r.stop2;
}

extern "C" __global__ void spot(const double *z,int designs,const double *p,int count,int use_stop,
          const double *info,double *data,double *heights,double *gaps,int *err){
    int q=blockIdx.x*blockDim.x+threadIdx.x,b=q/count,i=q%count;
    if(b>=designs)return;
    double a[38];
    for(int j=0;j<38;++j)a[j]=z[b*38+j];
    a[4]=info[3*(b/3*3)];
    double x=p[2*i],y=p[2*i+1];
    Ray r;
    int tries=0,rc=0;
    double target=0.;
    if(use_stop){
        Ray axis;
        rc=run(a,0.,0.,axis,true);
        if(rc){atomicMax(err,rc);return;}
        double h=sqrt(info[2]),tx=x*h,ty=y*h;
        rc=aim_one(a,tx,ty,axis,x,y,r,tries);
        if(!rc)target=err_stop(r,tx,ty);
    }else rc=run(a,x,y,r);
    if(rc){atomicMax(err,rc);return;}
    if(use_stop&&(!(jac_stop(r)>0.)||!(target<1.e-10))){atomicMax(err,120);return;}
    double *v=data+25*q;
    write(r,v);
    v[15]=x;v[16]=y;v[17]=jac_stop(r);v[18]=target;
    v[19]=min_sym(r.sx.x,r.sx.y,r.sy.x,r.sy.y);
    v[20]=min_sym(r.u.x,r.u.y,r.v.x,r.v.y);
    v[21]=tries;v[22]=r.sx.v;v[23]=r.sy.v;v[24]=r.sx.x+r.sy.y;
    for(int j=0;j<11;++j){
        heights[11*q+j]=r.cover[j];
        gaps[11*q+j]=r.step[j];
    }
}
// Angular-spectrum autocorrelation at explicitly requested frequencies.
// Newton bounds and pupil-domain cutoff match wave_pair.
extern "C" __global__ void transfer(const double *z,int designs,const double *p,int count,const double *info,
          const double *data,const double *freq,const double *lam,int nf,double *signals,int *err){
    int q=blockIdx.x*blockDim.x+threadIdx.x,i=q%count,f=(q/count)%nf,b=q/(count*nf);
    if(b>=designs)return;
    double a[38];
    for(int j=0;j<38;++j)a[j]=z[b*38+j];
    a[4]=info[3*(b/3*3)];
    if(atomicAdd(err,0)!=0)return;
    const double *o=data+(b*count+i)*25;
    double k=lam[b%3];
    double du=k*freq[2*f],dv=k*freq[2*f+1],x=p[2*i],y=p[2*i+1];
    double e=du,g=dv,u=o[2]+du,v=o[3]+dv;
    double ux=o[6],uy=o[7],vx=o[8],vy=o[9],det=o[12];
    double *s=signals+q*4;
    s[0]=s[1]=s[2]=s[3]=0.;
    Ray r;
    for(int j=0;j<10;++j){
        x+=(vy*e-uy*g)/det;y+=(ux*g-vx*e)/det;
        if(x*x+y*y>1.68*1.68)break;
        ++s[3];
        int rc=run(a,x,y,r);
        if(rc){
            if(x*x+y*y>1.08*1.08)break;
            atomicMax(err,rc);return;
        }
        e=u-r.u.v;g=v-r.v.v;
        if(e*e+g*g<1.e-24){
            if(x*x+y*y<=1.+1e-14){
                double ph=6.2831853071795864769*(r.opd.v-o[4])/k,w=sqrt(o[12]/r.det);
                s[0]=w*cos(ph);s[1]=w*sin(ph);s[2]=r.stop2;
            }
            break;
        }
        if(j==9){atomicMax(err,100);return;}
        ux=r.u.x;uy=r.u.y;vx=r.v.x;vy=r.v.y;det=r.det;
    }
}

