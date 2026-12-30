// Radial extent of the actual overlap. Each direction has a different
// boundary; reuse pupil derivative samples via a mirrored 2*N-point rule.
constexpr int RR=4,AA=6,TOT=AA*RR,PN=6+TOT,SPAN=1+TOT*3;
constexpr int NR=8*SPAN;
DEV double chordQ(int l){
    bool outside=l==0||l==3;
    double v=sqrt((3.+(outside?2.:-2.)*sqrt(6./5.))/7.);
    return .5*(1.+(l<2?-v:v));
}
DEV double chordWeight(int i){
    int l=i/AA;
    return (18.+(l==0||l==3?-sqrt(30.):sqrt(30.)))/(72.*AA);
}
DEV void sLocate(int p,double&u,double&v){
    if(p>=6){
        double r=sqrt(chordQ((p-6)/AA)),ang=((p-6)%AA+.5)*PI/AA;
        u=r*sin(ang);v=r*cos(ang);
    }else{
        u=p==3?1.:p>=4?.7071067811865475244:0.;
        v=p==1?1.:p==2?-1.:p==4?.7071067811865475244:p==5?-.7071067811865475244:0.;
    }
}
// The next two functions and SColor are prepended by the Python loader.
KERNEL void sPoly(const Lens*L,const SlopePoint*src,const SColor*mono,double*out,Quality*Q,Env*E){
    int b=blockIdx.x,s=blockIdx.y,i=threadIdx.x;
    int axis=s&1,w=i/TOT,t=i%TOT,group=3*(s/2);
    const SColor*e=mono+b*24+3*s;
    const SlopePoint*r=src+b*(12*PN)+PN*group;
    __shared__ double phase0[3][TOT],amp[3][TOT],weights[3][TOT],phase1[3][TOT],norm[3];
    if(i<3*TOT){
        const auto&v=r[PN*w+6+t];const auto&c=r[PN*w];
        double z=slopePhi(v,c,L[b].xp,axis,slopeMode==2);
        phase0[w][t]=slopeMode==2?-40.*PI*z:80.*PI*z/e[w].W;
        amp[w][t]=v.hit.logA;
    }
    __syncthreads();
    if(i<3*TOT){
        int j=t%AA,opp=AA-1-j;
        double omega=fabs(e[w].W),h=20.*wl0(w)/omega;
        double a=(j+.5)*PI/AA,mu=axis?sin(a):fabs(cos(a));
        double end=sqrt(1.-h*h*(1.-mu*mu))-h*mu;
        double target=end*end*chordQ(t/AA),q=sqrt(target);
        double logA=0.,value=0.;
        for(int m=0;m<RR;m++){
            double xm=chordQ(m),base=.5;
            for(int k=0;k<RR;k++)if(k!=m)base*=(target-chordQ(k))/(xm-chordQ(k));
            double u=base*(1.+q/sqrt(xm)),v=base*(1.-q/sqrt(xm));
            logA+=u*amp[w][m*AA+j]+v*amp[w][m*AA+opp];
            value+=u*phase0[w][m*AA+j]+(axis?-v:v)*phase0[w][m*AA+opp];
        }
        if(!axis)value-=40.*PI*(r[PN*w].hit.y-r[PN].hit.y);
        double weight=chordWeight(t)*end*end*exp(2.*logA);
        if(!isfinite(value+weight)){atomicAdd(&E[b].bad,1);value=0.;weight=0.;}
        weights[w][t]=weight;
        phase1[w][t]=value;
    }
    __syncthreads();
    if(i<3){
        double sum=0.;for(int j=0;j<TOT;j++)sum+=weights[i][j];
        norm[i]=(1.-e[i].d)/(3.*fmax(1.e-18,sum));
    }
    __syncthreads();
    double wt=0.,p=0.;
    if(i<3*TOT){wt=weights[w][t]*norm[w];p=phase1[w][t];}
    double loss=(e[0].d+e[1].d+e[2].d)/3.,av=sumblock(wt*p);
    if(axis)av=0.;
    double h=p-av,v=sumblock(.5*wt*h*h);
    double c=slopeMode?.05:loss+.5*v;
    double*z=out+b*NR+s*SPAN;
    if(i<3*TOT)z[i+1]=sqrt(fmax(0.,wt*c*.125))*h;
    if(i==0){
        z[0]=.3535533905932737622*loss;
        Q[b].m[s]=1.-sqrt(sq(loss)+2.*v*c);
    }
}
