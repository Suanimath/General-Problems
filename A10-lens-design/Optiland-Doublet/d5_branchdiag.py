"""Reproduce when tiny differences in a boundary line search cause
different trajectories, and separate this effect from solver error."""
from d5_conegpu import *
def diagnostic(tag='d5_branchDiag',n='4800',seed='248164',group='joint'):
    d=srcdata('d5_bestApex');goal,nom=targets(d,'match');f=d['f']
    rr=np.random.default_rng(int(seed));pool=pairs(1)
    ids=rr.choice(len(pool),int(n),False);I=pool[ids]
    L=G[I];Y=shape6(d,L,ids,'offset9632')
    sign=np.sign(Y[:,[1,3,5]]);order=np.sign(Y[:,0]);z=Y.copy()
    h=[]
    for k in orders[group]:
        a,v=fast(Y,L,f,goal,nom,k,False)
        y,b,*_=best6(Y,L,f,k,goal,nom,sign,order,stats=True)
        u,c,*_=best6(z,L,f,k,goal,nom,sign,order,stats=True)
        e=abs(v[:,1]-b)/(1.+b)
        diff=abs(v[:,1]-c)/(1.+c)
        gap=abs(Y-z)/(1.+abs(z))
        use,l,r=region(Y,L,f,k,sign,order,1./2.6,2.6)
        _,l1,r1=region(z,L,f,k,sign,order,1./2.6,2.6)
        bad=np.flatnonzero(diff>1.e-7)
        ex=[]
        for j in bad[:4]:
            ex.append(dict(row=int(j),xy=Y[j].tolist(),zr=z[j].tolist(),gap=float(gap[j].max()),
                bounds=[float(l[j]),float(r[j]),float(l1[j]),float(r1[j])],
                values=[float(v[j,1]),float(b[j]),float(c[j])],proposal=a[j].tolist(),reference=u[j].tolist()))
        print(k,'single',e.max(),'different',len(bad),'origins',gap.max(),'bounds',max(abs(l-l1).max(),abs(r-r1).max()),flush=True)
        h.append(dict(key=k,examples=ex,single=float(e.max()),different=int(len(bad))))
        Y=a;z=u
    Path('runs/'+tag+'.json').write_text(json.dumps(h,indent=1)+'\n')
if __name__=='__main__':diagnostic(*sys.argv[1:])
