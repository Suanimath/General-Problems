// Exact F-C axial and lateral transfer with fixed d-line ray endpoints.
struct DHGeometry {
    struct {double conditioning;}r;
    O6Window m;
    double f,A,low,ts,tg,tr;
    Q4V roots[12];
    int n,cut,boxes;
    DHD int solve(const DHRef&b,const double*o,const double*original,const double*g,int mode){
        bool self=true;for(int i=0;i<6;i++)self&=g[i]==original[i];
        f=b.f;A=b.M.a*(self?1.:BW_POST);
        ts=o[4]*(self?1.:BW_FRONT)/f;
        tg=o[5]*(self?1.:BW_GAP)/f;
        tr=o[6]*(self?1.:BW_REAR)/f;
        if(mode){
            ts*=g[1]/original[1];
            tr*=g[4]/original[4];
        }
        n=cut=boxes=0;r.conditioning=0.;low=0.;
        if(!(ts*f>=2.&&tr*f>=2.&&tg*f>.00001&&A>.04))return 0;
        m.set(g,ts,tg,tr);
        m.A=A;m.C=-1.;
        m.lo=BW_UL;m.span=BW_UH-BW_UL;m.bot=BW_PL;m.height=BW_PH-BW_PL;
        for(int k=0;k<3;k++){
            m.H[k]={1.,0.};m.V[k]={0.,1.};m.suffix[k]={1.,A};
        }
        Matrix6 F=b.F,C=b.C;
        F.space(b.M.a*f-b.axis);C.space(b.M.a*f-b.axis);
        m.target={F.a-C.a,(F.b-C.b)/f};
#ifdef DR_GC_TABLE
        if(!self){
            const double GC[2][5]=DR_GC_TABLE;
            m.target.x+=DR_GC*(GC[b.ordinal][0]-GC[b.ordinal][1]);
            m.target.y+=DR_GC*(GC[b.ordinal][2]-GC[b.ordinal][3]);
        }
#endif
        double e;
        n=m.solve(roots,boxes,cut,e);
        low=boxes;r.conditioning=e;
        return n;
    }
    DHD bool recover(int k,const DHRef&b,const double*g,double*S,double&df,double&dp){
        if(k<0||k>=n)return false;
        Q4V x=roots[k];
        if(!(x.x>.015&&x.x+m.g*x.y>.015))return false;
        double c[4];m.geo(x,c);
        for(int i=0;i<4;i++){
            if(!(fabs(c[i])<16.))return false;
            S[i]=c[i]/f;
        }
        S[4]=f*ts;S[5]=f*tg;S[6]=f*tr;S[7]=A*f;S[8]=6.25;S[9]=f;
        Matrix6 D=train6(S,g[1],g[4]);
        Matrix6 F=train6(S,g[0],g[3]),C=train6(S,g[2],g[5]);
        F.space(S[7]);C.space(S[7]);
        df=fmax(fabs(D.a-A),fabs(1.+f*D.c));
        dp=fmax(fabs(F.a-C.a-m.target.x),fabs((F.b-C.b)/f-m.target.y));
        return df<3.e-8&&dp<3.e-8;
    }
};
