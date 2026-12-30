// Two 3-element blocks meeting at the aperture stop, preserving each
// d-line first-order matrix while trading the Petzval sum between blocks.
using RHM=unsigned long long;
#define RHDEV __device__ __noinline__
#define RHG extern "C" __global__
struct RHSet {
    OHeight<6> group;
    OHPair cut;
    int i,j;
    double Z,P,minimum;
    double x[2],y[2];
    RHDEV bool chart(const double* ref,const double* glass,int start,
                  unsigned&rng,double amp,int chartId){
        double h=1.,p=0.;
        for(int k=0;k<start;k++){
            p-=.01*ref[k]*h;h+=p*ref[12+k];
        }
        group.in=p;P=0.;
        for(int k=0;k<6;k++){
            int s=start+k;
            if(!(h>0.))return false;
            group.h[k]=h;
            group.w[k]=1./glass[25+3*(s/2)];
            P+=.01*ref[s]/ref[25+3*(s/2)];
            p-=.01*ref[s]*h;
            if(k<5){
                group.b[k]=ref[12+s];
                h+=p*group.b[k];
            }
        }
        group.out=p;
        Z=group.shear();
        const int X[]={1,2,3,1,1,2},Y[]={2,3,4,3,4,4};
        i=X[chartId];j=Y[chartId];
        // Smooth variation in air-equivalent distance; a sub-micron gap
        // cannot safely absorb a finite difference in the axial height.
        double epsilon[5],ds=0.,b0=0.;
        for(int k=0;k<5;k++){
            epsilon[k]=.012*amp*(2.*rnd(rng)-1.);
            ds+=group.b[k]*epsilon[k];b0+=group.b[k];
        }
        double off=0.;
        for(int k=0;k<4;k++){
            off+=group.b[k]*(epsilon[k]-ds/b0);
            group.h[k+1]+=off;
            if(!(group.h[k+1]>0.))return false;
        }
        double top=-1.;int kp=-1;
        for(int k=0;k<5;k++){
            double u=group.b[k]/(group.h[k]*group.h[k+1]);
            if(u>top){top=u;kp=k;}
            double f=(start==6&&k==1)?3.:.35;
            group.b[k]*=exp(f*amp*(2.*rnd(rng)-1.));
        }
        if(kp<0)return false;
        group.b[kp]+=(Z-group.shear())*group.h[kp]*group.h[kp+1];
        if(!group.equation(i,j,Z,P,cut))return false;
        cut.solve(x,y,minimum);
        return isfinite(minimum);
    }
    RHDEV int update(double delta){
        cut.q-=delta;
        return cut.solve(x,y,minimum);
    }
    RHDEV double build(int branch,int s,double* z){
        group.h[i]=x[branch];group.h[j]=y[branch];
        double ph[6],petz=group.restore(ph);
        for(int k=0;k<6;k++){
            z[s+k]=100.*ph[k];
            if(k<5)z[12+s+k]=group.b[k];
        }
        return petz;
    }
};
// In a section with fixed other heights the image of P is (-inf,Pmax].
// So feasible Delta lies in [P_b-Pmax_b, Pmax_f-P_f] for the two sections.
RHG void prop6(const double* ref,const double* base,long long pairs,long long tries,
           long long seed0,double width,double amplitude,double* pool,RHM* counts){
    const int id=threadIdx.x+blockDim.x*blockIdx.x;
    if(id>=pairs*tries)return;
    const int trial=id%tries,pair=id/tries;
    const double*b=base+64*pair;
    unsigned rng=0x572c8315u^(unsigned(seed0)*0x6a7554a3u)^unsigned(id+1)*0x971826b9u;
    int ix=trial%6,iy=(trial/6+trial)%6;
    double amp=!trial?0.:amplitude*exp(-3.*rnd(rng));
    RHSet L,R;
    bool ok=L.chart(ref,b,0,rng,amp,ix)&&R.chart(ref,b,6,rng,amp,iy);
    for(int arm=0;arm<2;arm++){
        double*out=pool+((pair*2+arm)*tries*4+trial*4)*64;
        RHM*c=counts+arm*10;
        atomicAdd(c,1ULL);
        for(int k=0;k<4;k++){
            double*z=out+64*k;
            for(int i=0;i<64;i++)z[i]=b[i];
            z[48]=-1.;z[51]=arm;z[55]=ix+6*iy;z[58]=trial;z[59]=k;
        }
        if(!ok)continue;
        atomicAdd(c+1,1ULL);
        double lo=R.minimum,hi=-L.minimum;
        if(lo<=hi)atomicAdd(c+2,1ULL);
        if(lo>hi+1.e-13)continue;
        double delta=0.;
        if(arm){
            // Random coordinate in the section, biased to the minimum
            // necessary transfer. Preserve a small fraction of wide probes.
            double mid=fmin(hi,fmax(0.,lo));
            double x0=rnd(rng);
            if(trial%5==4)delta=lo+x0*(hi-lo);
            else{
                double end=x0<.5?lo:hi;
                double u=rnd(rng);
                delta=mid+copysign(fmin(fabs(end-mid),width)*u*u,end-mid);
            }
            if(!trial)delta=mid;
        }
        if(delta<lo-1.e-12||delta>hi+1.e-12)continue;
        int nl=L.update(delta),nr=R.update(-delta);
        if(!(nl&&nr))continue;
        atomicAdd(c+3,1ULL);
        if(arm&&fabs(delta)>1.e-14)atomicAdd(c+4,1ULL);
        for(int a=0;a<nl;a++)for(int d=0;d<nr;d++){
            double*z=out+(a+2*d)*64;
            double front=L.build(a,0,z),back=R.build(d,6,z);
            double phen=fmax(fabs(front-L.P-delta),fabs(back-R.P+delta));
            double err=fmax(diff(sub(z,0,5,false),sub(ref,0,5,false)),
                            diff(sub(z,6,11,false),sub(ref,6,11,false)));
            double move=0.,cap=0.;
            for(int k=0;k<12;k++){
                move=fmax(move,fabs(z[k]-ref[k]));
                cap=fmax(cap,fabs(z[k]));
            }
            atomicAdd(c+5,1ULL);
            if(!(isfinite(phen+err+cap)&&err<=5.e-8&&phen<=5.e-10))continue;
            atomicAdd(c+6,1ULL);
            if(!(fabs(z[0])>.25&&cap<=14.&&move<=6.))continue;
            atomicAdd(c+7,1ULL);
            z[48]=.02;z[52]=delta;z[53]=err;z[60]=phen;z[61]=move;z[62]=amp;z[63]=1.;
        }
    }
}
RHG void choose6(const double* start,const double* pool,const double* value,
                long long tries,double distance,double*out,double* info,RHM*counts){
    int row=blockIdx.x,P=4*tries,arm=row%2;
    RHM*c=counts+10*arm;
    double best=1.e70;int k=-1,n=0,far=0;
    double dmax=0.,er=0.,pe=0.;
    for(int j=row*P;j<(row+1)*P;j++){
        const double* z=pool+j*64,*q=value+j*4;
        if(!(z[48]>0.))continue;
        er=fmax(er,z[53]);pe=fmax(pe,z[60]);
        if(q[3])continue;
        n++;
        dmax=fmax(dmax,z[61]);
        if(z[61]<distance)continue;
        far++;
        if(q[0]<best){best=q[0];k=j;}
    }
    const double* origin=k<0?start+64*(row/2):pool+64*k;
    double*z=out+64*row;
    for(int i=0;i<64;i++)z[i]=origin[i];
    z[51]=arm;
    double* y=info+row*10;
    y[0]=n;y[1]=far;y[2]=k;y[3]=best;
    y[4]=dmax;y[5]=er;y[6]=pe;y[7]=z[52];y[8]=z[61];y[9]=z[63];
    atomicAdd(c+8,RHM(n));
    if(k>=0)atomicAdd(c+9,1ULL);
}
