// Fixed mechanical stop. The input disk is normalized to the exact d-line
// on-axis marginal stop height, not vignetting factors chosen at each field.
namespace {
inline double jac_stop(const Ray& r){return r.sx.x*r.sy.y-r.sx.y*r.sy.x;}
inline double err_stop(const Ray& r,double x,double y){
    return std::hypot(x-r.sx.v,y-r.sy.v);
}
inline double min_sym(double a,double b,double c,double d){
    // Smallest eigenvalue after orienting a local map by the sign of its trace.
    return (std::abs(a+d)-std::hypot(a-d,b+c))*.5;
}
inline int aim_one(const double* a,double x,double y,const Ray& origin,
                   double& p,double& q,Ray& r,int& cost){
    // Newton inversion on the same branch as the on-axis pupil. Never omit a
    // target if the ray or the inverse cannot be computed.
    r=origin;p=q=0.;cost=0;
    for(int iter=0;iter<16;++iter){
        double d=jac_stop(r);
        if(!(d>1.e-10))return 110;
        double ex=x-r.sx.v,ey=y-r.sy.v,e=std::hypot(ex,ey);
        if(e<2.e-12)return run(a,p,q,r);
        double dp=(ex*r.sy.y-ey*r.sx.y)/d,dq=(ey*r.sx.x-ex*r.sy.x)/d;
        double scale=1.;bool ok=false;
        for(int j=0;j<10;++j,scale*=.5){
            Ray t;
            double np=p+scale*dp,nq=q+scale*dq;
            ++cost;
            if(run(a,np,nq,t,true)||!(jac_stop(t)>1.e-10))continue;
            if(err_stop(t,x,y)<e){
                ok=true;r=t;p=np;q=nq;break;
            }
        }
        if(!ok)return 111;
    }
    return 112;
}
}
extern "C" int aim_disk(const double* a,int count,const double* xy,double radius,double* out){
    Ray axis;
    int rc=run(a,0.,0.,axis,true);
    if(rc)return rc;
    bool use_stop=radius>0.;
    for(int i=0;i<count;++i){
        double x=xy[2*i],y=xy[2*i+1],p=x,q=y;
        Ray r;int trials=0;
        rc=use_stop?aim_one(a,radius*x,radius*y,axis,p,q,r,trials):run(a,p,q,r);
        if(rc)return rc;
        double* v=out+i*25;
        write(r,v);
        v[15]=p;v[16]=q;
        v[17]=jac_stop(r);
        v[18]=use_stop?err_stop(r,radius*x,radius*y):0.;
        v[19]=min_sym(r.sx.x,r.sx.y,r.sy.x,r.sy.y);
        v[20]=min_sym(r.u.x,r.u.y,r.v.x,r.v.y);
        v[21]=trials;
        v[22]=r.sx.v;v[23]=r.sy.v;v[24]=r.sx.x+r.sy.y;
    }
    return 0;
}
