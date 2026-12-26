// Normalized rFFT state, arrays [member, channel, y, x]. The S used in
// van Gastelen et al. (23) is the symmetric gradient, with no extra factor 2.
using Z = double2;

extern "C" __global__ void smag_flux(
        int B,int R,double length2,const double *v,double *flux) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*R) return;
    int b=i/R,j=i%R;
    v+=b*7*R+j;
    flux+=b*2*R+j;
    double a=v[2*R], c=v[3*R], omega=v[4*R];
    // sqrt(2 tr(S^2)) = 2 sqrt(a^2+c^2), div S = Laplacian(u)/2.
    double half_nu_t=length2*sqrt(a*a+c*c);
    flux[0]=-v[0]*omega+half_nu_t*v[5*R];
    flux[R]=-v[R]*omega+half_nu_t*v[6*R];
}

extern "C" __global__ void smag_step(
        int B,int N,int stage,int U,int P,int R,double beta,
        const int *offset,const Z *out,const double *linear,
        const double *addend,const double *force,Z *w,Z *acc,Z *probe) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=B*U) return;
    int j=i%U,b=i/U,p=offset[j];
    if(p<0 || !j) {
        if(stage<0) probe[i]={};
        else { w[i]={}; acc[i]={}; }
        return;
    }
    int h=N/2, iy=j/(h+1);
    double x=j%(h+1), y=iy>h ? iy-N : iy;
    Z fx=out[2*b*P+p], fy=out[(2*b+1)*P+p];
    // cuFFT D2Z is unnormalized. Divide by the padded physical grid area.
    Z rhs={-(x*fx.y+y*fy.y)/R,(x*fx.x+y*fy.x)/R};
    if(stage<0) {
        probe[i]=rhs;
        return;
    }
    Z f={rhs.x+beta*acc[i].x+force[j], rhs.y+beta*acc[i].y};
    acc[i]=f;
    double a=linear[stage*U+j], c=addend[stage*U+j];
    w[i]={a*w[i].x+c*f.x,a*w[i].y+c*f.y};
}
