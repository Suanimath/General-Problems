"""Exact d-line replacement of two separated thick lenses by a cemented pair.

For arbitrary nonzero reduced glass thickness u,v choose the 3 powers of
R(r)T(v)R(f)T(u)R(l) to match the original ABCD matrix exactly. Only try
real glasses in this step; dispersion and Petzval curvature then rank
seeds. Verify using full rays, constrained optimization and a common blank.
"""
from p4_bond import *
from itertools import product

def functions(x,j):
    g=inverse(x[25:].reshape(6,3))
    a,b,c,d=x[2*j:2*j+4]*np.array([1,-1,1,-1])*.0065
    u,t,v=x[12+2*j:15+2*j]/[1.65,1.,1.65]
    gl,gr=g[j:j+2]
    z=(gl-1.)/(gl[1]-1.);y=(gr-1.)/(gr[1]-1.)
    vals=[(a*z,u*gl[1]/gl),(b*z,t),(c*y,v*gr[1]/gr),(d*y,0.)]
    A,B,C,D=1.,0.,0.,1.
    for power,w in vals:
        C=C-A*power;D=D-B*power
        A=A+w*C;B=B+w*D
    pet=(a+b)/gl[1]+(c+d)/gr[1]
    return (A,B,C,D),pet,(a,b,c,d),(u,t,v)

def design(target,u,v):
    a,b,c,d=(w[1]for w in target)
    f=(u+v-b)/(u*v)
    l=(1.-v*f-a)/b;r=(1.-u*f-d)/b
    assert abs(-l*(1-v*r)-r-f*(1-r*v)*(1-u*l)+r*u*l-c)<1.e-9
    return l,f,r

def powerCheck(target,U,V,par):
    l,f,r=par
    # A = 1 - v*f - B*l, B = u+v-u*v*f, C = -l - f(1-u*l) - r*A
    B=U+V-U*V*f;A=1.-V*f-B*l
    C=-l-f*(1.-U*l)-r*A;D=1.-U*f-B*r
    return (A-target[0],B-target[1],C-target[2],D-target[3])


def build_seed(x,I,j,left,right,u,v,powers,mask):
    L,F,R=powers
    a=2*j;nl,nr=G[[left,right],1]
    idx=I.copy();idx[j]=left;idx[j+1]=right
    z=x.copy()
    z[25:]=h[idx].ravel()
    z[a:a+4]=np.r_[L,-F*(nl-1)/(nr-nl),F*(nr-1)/(nr-nl),-R]/.0065
    z[12+a:15+a]=[1.65*u,0.,1.65*v]
    return union(z,mask),idx
def slices(base,j):
    target,pet,cur,th=functions(base,j)
    u,t,v=th
    a,b,c,d=cur;F=b+c-t*b*c
    request=[(u+t*c/F,v+t*b/F),(u+t*.5,v+t*.5),(u,v)]
    s=u+t+v
    for total in [s,s-.35*t,s-.64*t,s*.83,s*1.1]:
        for q in [.1,.18,.28,.4,.5,.6,.7,.82,.9]:
            request.append((total*q,total*(1.-q)))
    for U,V in dict.fromkeys(request):
        if min(U,V)<.70:continue
        power=design(target,U,V)
        if max(abs(np.array(power)))>.121:continue
        yield U,V,power

def samples(j,x,I,seed,per=52000):
    rng=np.random.default_rng(seed)
    k=int(per)**1
    left=rng.choice(catalogue,k);right=rng.choice(catalogue,k)
    # Also cross each anomalous front glass and current glass against all others.
    a,b=np.meshgrid(np.unique(np.r_[rare,I]),catalogue)
    left,right=np.r_[left,a.ravel(),b.ravel()],np.r_[right,b.ravel(),a.ravel()]
    target,pet,cur,th=functions(x,j)
    F=traceBond(0,11,7);F(x,1,5)
    r=np.sqrt(F.rad.max(axis=1))[2*j:2*j+4].max()/F.S[44]
    seeds=[]
    for U,V,powers in slices(x,j):
        L,f,R=powers
        nl,nr=G[left,1],G[right,1]
        good=(abs(nr-nl)>max(.002,abs(f)*r/.96)) & (abs(L)*r<.975*(nl-1.)) & (abs(R)*r<.975*(nr-1.))
        if not good.any():continue
        i=left[good];k=right[good];l=G[i].T;q=G[k].T

        nl,nr=l[1],q[1]
        c0,cm,c1=L/(nl-1.),f/(nr-nl),R/(1.-nr)
        z=lambda c:r*r*c/(1.+np.sqrt(np.maximum(0.,1.-(r*c)**2)))
        w=U*nl;h2=V*nr
        edge0=w+z(cm)-z(c0);edge1=h2+z(c1)-z(cm)
        deficit=(np.maximum(0.,.9-F.S[44]*edge0)**2+np.maximum(0.,.9-F.S[44]*edge1)**2+
                 np.maximum(0.,1.95-F.S[44]*w)**2+np.maximum(0.,1.95-F.S[44]*h2)**2)
        P=L/nl+f/(nl*nr)+R/nr
        Dp=P-pet
        # slope units for representative paraxial heights and field rays
        z1=l-1.;z2=q-1.
        full=powerCheck(target=np.array(target)[:,:,None],U=w/l,V=h2/q,par=(z1*c0,(q-l)*cm,-z2*c1))
        A,B,C,D=full
        error=(A*A*4.+B*B*.004+C*C*160.+D*D).sum(0)
        shift=(U*nl+V*nr-th[0]*G[I[j],1]-th[1]-th[2]*G[I[j+1],1])**2
        combo=error+1.e-4*deficit+1.e-8*shift
        for kind,loss in enumerate((combo,combo+.05*Dp**2,combo+1.5*Dp**2,combo+1.e-4*cm**2+5.e-7*shift)):
            num=min(12,len(loss))
            for t in np.argpartition(loss,num-1)[:num]:
                seeds.append((loss[t],kind,i[t],k[t],U,V,powers))
    return seeds

def bank(j,x,I,seed,per,limit):
    """Diversity on paraxial family, curvature and glass pair."""
    a=samples(j,x,I,seed,per)
    filt=sorted(a,key=lambda q:q[0])
    seen=set();counts={}
    for step in [2,7,100]:
        for loss,kind,l,r,u,v,p in filt:
            if (l,r,u,v) in seen:continue
            group=(l,r)
            # avoid a single power split exhausting the entire proposal pool
            if counts.get(group,0)>=step or counts.get((u,v),0)>=3*step:continue
            seen.add((l,r,u,v))
            counts[group]=counts.get(group,0)+1
            counts[u,v]=counts.get((u,v),0)+1
            z,i=build_seed(x,I,j,l,r,u,v,p,1<<j)
            yield loss,kind,z,i
            if len(seen)>=limit:return


def discover(key,tag,which='4',limit='85',per='26000',seed='517'):
    t=time.monotonic()
    x,I,_=baseline(key)
    ans=[];stats={}
    for letter in which:
        j=int(letter)-1
        F=traceBond(1<<j,11,4)
        rank=[];valid=0;count=0
        for r,k,y,i in bank(j,x,I,int(seed)+j,int(per),int(limit)):
            count+=1
            a=F(y,1,4)
            if a is None:continue
            valid+=1
            b=refit(y,1<<j,11,exact(i),[(4,3.,38),(7,20.,33)],reg=.001)
            if b is None:continue
            z,c,logs=b
            rank.append((float(c),z,i,logs))
        rank.sort(key=lambda q:q[0])
        stats[letter]=dict(raw=count,valid=valid,fit=len(rank))
        print('screen',j+1,stats[letter],[round(z[0],7)for z in rank[:4]],time.monotonic()-t,flush=True)
        for c,y,i,logs in rank[:min(16,len(rank))]:
            b=refit(y,1<<j,11,exact(i),[(7,10.,42),(13,91.,43),(14,500.,24)],reg=.0004)
            if b is None:continue
            z,v,hist=b
            ans.append((float(v),z,i,j,logs+hist))
        if ans:
            ans.sort(key=lambda q:q[0])
            v,z,i,j,l=ans[0]
            print('best',v,desc(i),j+1,'elapsed',time.monotonic()-t,flush=True)
            np.savez('models/'+tag+'.npz',source=key,c=[r[0]for r in ans],x=[r[1]for r in ans],I=[r[2]for r in ans],
                faces=[r[3]+1 for r in ans],logs=[r[4]for r in ans])
        Path('runs/'+tag+'_fusion.json').write_text(json.dumps(dict(source=key,groups=stats,ranked=[r[0] for r in ans],seconds=time.monotonic()-t),indent=1)+'\n')
if __name__=='__main__':discover(*sys.argv[1:])

