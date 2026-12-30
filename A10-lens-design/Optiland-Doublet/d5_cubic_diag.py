"""Diagnose excluded roots on self-inverse cubic test."""
from d5_cubic import *
def run(src='d5_cubic',tag='d5_cubicDiag'):
    data=json.load(open('runs/'+src+'.json'))
    X,I,key,labs=pools()
    rec=[]
    for j in data['ids']:
        x=X[j];i=I[j];gl=G[i]
        t=goals(x,gl);d=params3(t,i[None,:])
        n,m,q,u,z,A,P,Z,U=d[0]
        p=describe(x,gl)[0]
        r0=p[6];r=p[-1]-1.
        tau=z/(1.+z/m)
        D=np.polynomial.Polynomial([-tau*Z,(q*tau-m*A)/n])
        E=u+1.+Z-u*U-q*u
        xi=tau*E+u+1.-m*A*(P+u/n)
        y=np.polynomial.Polynomial([0.,1.])
        Q=(y-u)*D+xi*y
        K=u*D*(y-u)+xi*y*y/n
        T=E*D+xi*(Z-q*y/n)
        F=(Z*Q-q*K)*((u-z)*D+tau*T)/A+Q*(u*(u+1.)*D+z*(T-(u+1.)*D))
        a,Y,c=solve3(d)
        y2=recover(Y,i[None,:][a],100.+x[8]+a)
        diff=np.max(abs(y2[:,:6]-x[:6])/(1.+abs(x[:6])),1)
        q2=p[-1]*r0-u
        row=dict(index=j,model=labs[key[j,0]],slot=int(key[j,1]),original=r0,shape=x.tolist(),materials=i.tolist(),
                 target=d.tolist(),xi=xi,focus_coefficient=D(r0),Q2=q2,branch=r,
                 residual=F(r0),der=F.deriv()(r0),roots=F.roots().real.tolist(),dist=diff.tolist(),limit=20.)
        print(j,r0,round(q2,7),D(r0),F.deriv()(r0),np.min(diff,initial=1.e12),flush=True)
        rec.append(row)
    Path('runs/'+tag+'.json').write_text(json.dumps(rec,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
