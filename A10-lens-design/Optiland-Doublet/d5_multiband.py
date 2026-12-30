"""Prove upper bounds for positive and negative integer powers on all
63 nonempty subsets of the signed six-variable chart. Extra indeterminates
for colour factors can only enlarge the support after substitution."""
from flint import fmpz_mpoly_ctx
from pathlib import Path
import json,hashlib
def surface_support():
    vars=tuple('uHTWKA')+('ui','Hi','Ti','Wi','Ki','Ai','n','m','af','bf','rn','rr','gr','mi')
    R=fmpz_mpoly_ctx.get(vars)
    u,H,T,W,K,A,U,J,V,B,L,F,n,m,af,bf,rn,r,gam,mi=R.gens()
    x=(H-u)*V;z=(u*A-W)*L
    v=(1+T)*u*J;D=(1+T)*W*J-1
    y=(u+z*D)*B
    v4=(W-K-A*D)*B*F
    # Common factor n^2 m^2 (n-1)^2(m-1)^2. Columns are scaled
    # by n-1 or m-1 to clear all remaining denominators.
    cn=m**2*(m-1)**2;cm=n**2*(n-1)**2
    X=[(-x*cn,-x,n-1),((H*U)*(x-n*n*u)*cn,n*u-x,n*v-1),
       ((W*U)*(m*m*u-z)*cm,m*u-z,m*v-y),(A*(m*m+z)*cm,-(m+z),m*v4-y)]
    S=sum(a*b*b for a,b,c in X)
    Q=sum(a*b*c for a,b,c in X)
    E=sum(a*c*c for a,b,c in X)
    Pet=m*(-x-u*(u-x)*J)+n*(u*(u-z)*B+(1+z)*F)
    h=H*U;g=(W-H)*U*U
    hn=h+bf*(h-1);bn=rn*T*U
    pn=af*(u+bf*x*(v-1));vn=v+bf*(v-1)
    ell=(m+z)*K*U
    d=(u-z)*(m+z)*K*B
    e=1+u-r*d*mi
    def formula(p,q):return h*q-u*p+gam*(e*(p+g*q)+ell*q*mi)
    return vars,dict(S=S,Q=Q,E=E,Pet=Pet,axial=formula(hn,pn),chief=formula(bn,vn))
def support(p):
    out={}
    for key,value in p.to_dict().items():
        k=tuple(int(key[j]-key[6+j])for j in range(6))+tuple(key[12:])
        out[k]=out.get(k,0)+int(value)
    ans=sorted((k,v)for k,v in out.items()if v)
    return dict(size=len(ans),hash=hashlib.sha256(str(ans).encode()).hexdigest(),
                powers=sorted(set(k[:6]for k,v in ans)))
def run(tag='d5_multiband'):
    vars,polys=surface_support();support0={k:support(v)for k,v in polys.items()}
    data={}
    for mask in range(1,64):
        take=[i for i in range(6) if mask>>i&1]
        key=''.join(vars[i]for i in take)
        r={}
        for k,p in support0.items():
            e=[sum(a[i]for i in take)for a in p['powers']]+[0]
            r[k]=[min(e),max(e)]
        low=min(z[0]for z in r.values());high=max(z[1]for z in r.values())
        r.update(all=[low,high],degree=2*(high-low))
        data[key]=r
    for k in 'uHTWKA':print(k,data[k],flush=True)
    print('max degree',max(r['degree']for r in data.values()),'terms',[(k,len(p['powers']))for k,p in support0.items()],flush=True)
    cfg=dict(vars=vars,support=support0,axes=data,designs=len(data))
    Path('runs/'+tag+'.json').write_text(json.dumps(cfg,indent=1)+'\n')
if __name__=='__main__':run()
