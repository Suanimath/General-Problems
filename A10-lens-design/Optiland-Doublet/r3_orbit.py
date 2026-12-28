"""Physical entrance stop. Synthesize both signs of the first curvature."""
import r3_curved as swing
import r3_pivot as pv
from r3_glass import *
from base import measure


def core(wide):
    sub=swing.substitute
    probe=pv.source()
    probe=sub(probe,'c[0]>0.&&A>.10','fabs(c[0])*rho<.99999&&A>.10')
    # Use the same positive path lengths in the two orientation tests.
    # With p1>0 the real second hit is outside the entrance radius.
    for s in ['p','s']:
        old='.25+.72*'+s+'[0]'
        x='x'if s=='s'else 'z[2]'
        probe=sub(probe,old,'1.-copysign(.75-.72*'+s+'[0],-'+x+')')
        if wide:
            u=s+'[2]'
            probe=sub(probe,'.014+.6'+('0'if s=='p'else'')+'*'+u,'.014+.6*'+u+'/(1.-.975*'+u+')')
    return probe


def choice(U,side,law,sign,wide,rho=6.25):
    z=pv.choice(U,side,law,rho)
    if wide:
        z[:,2]=-(.015+1.6*U[:,0]**2)
        z[:,4]=3.6*(U[:,2]-.5)
    if sign:z[:,2]*=-1.
    return z


def host(g,par,s,mode,steps,wide):
    return pv.pivot(g,par,s,mode,steps,src=core(wide))


def sample(tag='r3orbitSeed',power=15):
    v=pv.reference();info=[]
    for side in (0,1):
        u=pv.qmc.Sobol(d=12,seed=514466+side).random_base2(power)
        i=np.random.default_rng(98254+side).integers(len(v),size=len(u))
        p=v[i]
        if side:p=p[:,::-1].copy()
        s=np.ascontiguousarray(u[:,8:])
        for b in range(2):
            for sign in (0,1):
                y=choice(u,side,1,sign,b)
                for m in [0,1,2]:
                    a,l,x,c,_=host(G[p],y,s,m,12,b)
                    k=np.flatnonzero(c==1)
                    val=[]
                    for t in k:
                        r,vio,_=measure(x[t,:9],p[t],0,1,0.)
                        if vio<=1.e-7 and np.isfinite(r):val.append(((r/20.)**2,t))
                    best=float(min(val)[0]) if val else None
                    d=dict(order=side,wide=b,sign=sign,mode=m,roots=len(k),pass_count=len(val),score=best,
                              negative=int((x[k,0]<0.).sum()),directions=len(u))
                    info.append(d)
                    print(side,b,sign,m,len(k),d['negative'],len(val),best)
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':sample(*sys.argv[1:2],*map(int,sys.argv[2:3]))

