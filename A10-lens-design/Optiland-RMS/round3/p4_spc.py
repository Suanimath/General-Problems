"""Move a null meniscus between air gaps, price a small difference in
surface powers, and use both sides of stationary nulls as insertion seeds.
Reference for the null-element construction:
https://home.imphys.tudelft.nl/~fbociort/invited_spie_2007.pdf
Only interior approximations are searched for saddle seeds. A sign change
here is a numerical construction, not a certificate of the Morse index.
"""
from p4_meniscus import *
from scipy.optimize import nnls,brentq

def move(x,I,old,slot,j,where,idnew):
    # Delete equal-curvature, zero-thickness null at old. Insert a new
    # one before element j of the remaining five, with the stop following
    # the identity of the original stop surface throughout the move.
    assert abs(x[old*2]-x[old*2+1])<1.e-8 and abs(x[12+2*old])<1.e-8
    real=np.delete(np.arange(6),old)
    face=slot-6
    k=int(np.flatnonzero(real==face//2)[0])
    target=6+2*(k+int(j<=k))+face%2
    power=x[:12].reshape(6,2)[real]
    thickness=x[12:23:2][real]
    gaps=x[13:23:2]
    air=np.array([gaps[a:b].sum()for a,b in zip(real[:-1],real[1:])])
    if j==0:air=np.r_[where,air]
    elif j==5:air=np.r_[air,where]
    else:
        t=air[j-1];air=np.insert(air,j,(1.-where)*t);air[j-1]=where*t
    Y=x.copy();Y[:12]=np.insert(power,j,[0.,0.],axis=0).ravel()
    Y[12:23:2]=np.insert(thickness,j,0.)
    Y[13:23:2]=air
    idx=np.insert(I[real],j,idnew);Y[25:]=h[idx].ravel()
    return Y,idx,int(target)

def normal(x,j,slot,curve,k=7):
    a=x.copy();a[2*j:2*j+2]=curve
    result=beam(slot,k)(a,26,4)
    if result is None:return None
    v,w=result;g=adjust(w[0],j,0.)
    if min(g)<-.008:return None
    grad=v[1:]@v[0]
    active=np.flatnonzero(g<.00015)
    active=np.setdiff1d(active,np.array([6*j,6*j+1]))
    # Hold the inter-lens gap split fixed while estimating the multipliers.
    m=basis(a,j);m=m[(m[:,2*j]==0.)&(m[:,2*j+1]==0.)]
    L=grad.copy();lam=[]
    if len(active):
        J=w[1:][:,active]
        lam,e=nnls(m@J,m@grad)
        L-=J@lam
    d=.5*(L[2*j]-L[2*j+1])
    return d,np.linalg.norm(m@L),min(g),np.linalg.norm(v[0]),L[2*j]+L[2*j+1]

def roots(x,j,slot):
    samples=np.arange(-13.6,13.61,.8)
    cur=[normal(x,j,slot,z,7)for z in samples]
    def d(z):
        a=normal(x,j,slot,z,13)
        if a is None:raise ValueError('blocked')
        return a[0]
    candidates=[]
    for i,(a,b)in enumerate(zip(cur[:-1],cur[1:])):
        if a is None or b is None or a[0]*b[0]>0:continue
        u,v=samples[i:i+2]
        try:
            if d(u)*d(v)>0:
                u-=.4;v+=.4
            y=brentq(d,u,v,xtol=3.e-7)
            slope=(d(y+.01)-d(y-.01))/.02
            candidates.append((y,slope,*normal(x,j,slot,y,13)))
        except ValueError:continue
    return candidates


def survey(src='p4null',tag='p4roots',keys='0,3'):
    p=np.load('models/'+src+'.npz')
    materials=np.unique(np.r_[I0,rare,[names.index(key)for key in ('OHARA:LAH52','SCHOTT:N-BK7','OHARA:S-FPL51','HOYA:TAFD65','SUMITA:K-PSFn2')]]).astype(int)
    start=time.monotonic();count=0;items=[]
    for key in map(int,keys.split(',')):
        x=p['x'][key];old=p['j'][key]
        for j in range(6):
            for u in ((.1,1.8,4.)if j in (0,5) else (.12,.5,.88)):
                for mat in materials:
                    y,I,slot=move(x,p['I'],old,p['slot'],j,u,mat)
                    sol=roots(y,j,slot);count+=1
                    for v in sol:
                        items.append((key,j,u,mat,slot,*v))
            print('roots',key,j,'tested',count,'identified',len(items),'seconds',time.monotonic()-start,flush=True)
    np.savez('models/'+tag+'.npz',seeds=items,cases=count,src=src)
    if items:print('range',np.min(items,axis=0),np.max(items,axis=0))

if __name__=='__main__' and sys.argv[1]=='survey':survey(*sys.argv[2:])


def start_from(seeds,p,row):
    info=seeds[row];key,j,u,mat,slot,curve,slope=info[:7]
    key,j,mat,slot=map(int,(key,j,mat,slot))
    Y,I,q=move(p['x'][key],p['I'],int(p['j'][key]),int(p['slot']),j,u,mat)
    assert q==slot
    Y[2*j:2*j+2]=curve
    return Y,I,j,q,curve,slope
def grow(Y,j,q,curve,slope,sign,shift):
    free=basis(Y,j,False)
    frozen=basis(Y,j,True)
    # Mixed term slope*delta_bend*delta_power in the local Lagrangian:
    # take both signs, with the sign of the product chosen to be negative.
    b=curve+shift*sign
    dp=-np.sign(slope)*sign*shift*.36
    y=Y.copy()
    y[2*j:2*j+2]=b+np.array([dp,-dp])*.5
    y[12+2*j]=.21*1.65/(20./y[25+3*j])
    if j>0:y[11+2*j]-=.06
    if j<5:y[13+2*j]-=.06
    if beam(q,4)(y,1,4)is None:return None
    seq=[]
    for t,nn,w,k,M in [(.05,14,3.,4,frozen),(.11,42,2.,4,free),(.40,41,4.,4,free),(.82,34,4.,7,free),
                        (1.,55,10.,7,free),(1.,44,44.,13,free)]:
        res=evolve(y,q,j,t,M,nn,k,w)
        if res is None:return None
        y,c,s=res;seq.append(c)
        if c>15.:return None
    if c<.38:
        res=evolve(y,q,j,1.,free,37,14,320.)
        if res is None:return None
        y,c,s=res
    return y,c,s,seq

def regrow(src,out,shift='.85',cut='0',last='5000'):
    data=np.load('models/'+src+'.npz')
    p=np.load('models/'+str(data['src'])+'.npz')
    seeds=data['seeds']
    lower=int(cut);upper=min(len(seeds),int(last));amount=float(shift)
    score=np.full((upper-lower,2),np.inf);margin=np.full_like(score,-np.inf)
    X=np.full((*score.shape,43),np.nan);ids=[];slots=[]
    history=np.full((*score.shape,6),np.nan)
    t0=time.monotonic();best=np.inf
    for k in range(lower,upper):
        y,I,j,q,root,slope=start_from(seeds,p,k)
        ids.append(I);slots.append(q)
        for l,sign in enumerate((-1.,1.)):
            solution=grow(y,j,q,root,slope,sign,amount)
            if solution is None:continue
            z,c,s,seq=solution
            a=k-lower;score[a,l]=c;margin[a,l]=s;history[a,l]=seq;X[a,l]=z
            if c<best:
                print('best',k,j,q,sign,c,s,desc(I),flush=True)
                best=c
        if k%40==0:print('step',k,'time',time.monotonic()-t0,flush=True)
    np.savez('models/'+out+'.npz',score=score,margin=margin,x=X,I=ids,slots=slots,source=src,
             history=history,rows=np.arange(lower,upper),shift=amount)
    print('end',np.isfinite(score).sum(),score.size,best,'seconds',time.monotonic()-t0)
if __name__=='__main__' and sys.argv[1]=='grow':regrow(*sys.argv[2:])

