// Appended to trace.cu. Smooth first variations at an already aimed,
// unobstructed ray. Each thread owns one ray and its own tape and output.
struct Tape {Vec p,d; double t,eta,k,ct;};
static_assert(sizeof(Tape)==10*sizeof(double),"ray tape layout");

extern "C" __global__ void pullback(const double* rows,int n,int stop,const double* fields,
        const double* uvw,int samples,const Observation* obs,const double* seeds,int channels,
        int start,int count,Tape* workspace,double* out,int* valid) {
    int id=blockIdx.x*blockDim.x+threadIdx.x;
    if(id>=count)return;
    valid[id]=0;
    int ray=start+id,w=(ray/samples)%3;
    const Observation& o=obs[ray];
    if(o.status!=1.||o.sigma<=1.e-13)return;
    const double* target=uvw+3*(ray%samples);
    double angle=fields[ray/(3*samples)]*RAD;
    Vec p={o.X,o.Y,0.},d={0.,sin(angle),cos(angle)};
    Vec px={1.,0.,0.},py={0.,1.,0.},dx={},dy={};
    Target J={};
    double index=1.;
    Tape* t=workspace+id*n;
    for(int j=0;j<n;j++){
        const double* s=rows+6*j;
        Face h; Bend r;
        if(intersect(p,d,s[0],h)<0||refract(d,h,index/s[3+w],r)<0)return;
        t[j]={h.p,d,h.t,r.eta,r.k,r.ct};
        px=move_tangent(px,dx,d,h);
        py=move_tangent(py,dy,d,h);
        if(j==stop)J={px.x,py.x,px.y,py.y};
        dx=bend_tangent(px,dx,s[0],h,r);
        dy=bend_tangent(py,dy,s[0],h,r);
        d=r.d;p=h.p;p.z-=s[1];index=s[3+w];
    }
    double L=-p.z/d.z,sx=d.x/d.z,sy=d.y/d.z;
    double det=J.x*J.v-J.y*J.u;
    if(!(L>=0.)||!isfinite(det)||!(fabs(det)>1.e-25)||
       !(hypot(p.x+L*d.x-o.x,p.y+L*d.y-o.y)<1.e-10)||
       !(hypot(sx-o.sx,sy-o.sy)<1.e-12))return;

    // Layout per channel: n curvatures, n spacings, n*3 indices, radius,
    // and a dimensionless stationarity residual for the two launch coordinates.
    for(int channel=0;channel<channels;channel++){
        const double* g=seeds+4*(ray*channels+channel);
        double* grad=out+(id*channels+channel)*(5*n+2);
        // Reverse projection to a plane, including derivative of dx/dz,dy/dz.
        Vec barp={g[0],g[1],-sx*g[0]-sy*g[1]};
        Vec bard=barp*L+Vec{g[2]/d.z,g[3]/d.z,-(sx*g[2]+sy*g[3])/d.z};
        double gx=barp.dot(px)+bard.dot(dx),gy=barp.dot(py)+bard.dot(dy);
        // J^T mu = d loss / d launch. Subtract mu at the physical stop.
        double mx=(J.v*gx-J.u*gy)/det,my=(J.x*gy-J.y*gx)/det;
        grad[5*n]=mx*target[0]+my*target[1];
        double scale=1.+fabs(gx)+fabs(gy)+fabs(mx)+fabs(my);
        Vec outgoing=d;
        for(int j=n-1;j>=0;j--){
            const Tape& h=t[j];
            const double* s=rows+6*j;
            Vec N={-s[0]*h.p.x,-s[0]*h.p.y,1.-s[0]*h.p.z};
            double ci=N.dot(h.d);
            grad[n+j]=-barp.z;
            // Transpose of the unit-direction constraint in Snell's law.
            Vec q=bard+outgoing*(-N.dot(bard)/h.ct);
            double eta_grad=q.dot(h.d)/s[3+w];
            if(j>0)grad[2*n+3*(j-1)+w]+=eta_grad;
            grad[2*n+3*j+w]-=h.eta*eta_grad;
            Vec hit=barp+q*(-s[0]*h.k);
            if(j==stop){hit.x-=mx;hit.y-=my;}
            // F=h_z-c|h|²/2=0. Curvature affects both sag and the normal.
            double normal_term=hit.dot(h.d)/ci;
            grad[j]=.5*normal_term*h.p.dot(h.p)-h.k*q.dot(h.p);
            barp=hit+N*(-normal_term);
            bard=q*h.eta+barp*h.t;
            outgoing=h.d;
        }
        grad[5*n+1]=hypot(barp.x,barp.y)/scale;
    }
    valid[id]=1;
}
