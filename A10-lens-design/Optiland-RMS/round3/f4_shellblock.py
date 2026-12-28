"""Spherical air shells at every interior gap with two outer compensators.

A d-line matrix and a fixed axial track determine the outer powers and
a quadratic for the signed common center radius. The trials use actual
glasses, with the same material reappearing at two distinct elements allowed.
"""
from f4_transfer import *
def pair_options(b,j,count):
    I,d=deltas(b);k=j//2
    entries={tuple(I):'base'}
    def add_pair(a,c,reason):
        idx=I.copy()
        idx[k]=a;idx[k+1]=c
        entries.setdefault(tuple(idx),reason)
    add_pair(I[k+1],I[k],'swap')
    for scale in ([.06,2.,1.],[.8,1.,1.]):
        a,c=[np.argsort(np.linalg.norm(d[q]*scale,axis=1))[:count]for q in (k,k+1)]
        for l in a:
            for r in c:add_pair(l,r,'near')
    for m in [0,1]:
        loc=k+m
        # Sample wide index offsets at the closest available colour slope.
        for n in [1.46,1.51,1.60,1.68,1.76,1.83,1.97]:
            dist=abs(G[:,1]-n)*3.+np.linalg.norm(d[loc,:,1:],axis=1)
            idx=I.copy();idx[loc]=np.argmin(dist)
            entries.setdefault(tuple(idx),'remote')
    return entries
def proposals(x,old,new,j):
    assert j in (1,3,5,7,9)
    P,L,w=system(x,old);k=j//2
    A,B,C,D=matrix(P,L,j-1,j+2)
    if abs(B)<.001:return None
    n,m=new[k:k+2,1];alpha=1.-n;beta=m-1.
    T=sum(x[11+j:14+j]);scale=-x[24]*matrix(P,L)[2]
    low=2./scale
    old_gap=x[12+j]
    available=T-2*low
    if available<1.e-5:return None
    grid=[2.e-6,6.e-5,.00035,.0015,.006,.035,.18,.8,1.6,old_gap,available*.65]
    grid=[v for v in sorted(set(grid))if 1.e-8<v<available]
    g,bias=np.meshgrid(grid,np.r_[.00002,np.linspace(.05,.95,10),.99998])
    g=g.ravel();bias=bias.ravel()
    left=low+bias*(available-g)
    # Also include the old thickness share independent of axial gap.
    g=np.r_[g,grid]
    left=np.r_[left,low+(available-np.array(grid))*np.clip((x[11+j]-low)/max(1.e-6,available-old_gap),0.,1.)]
    right=T-left-g
    l=left/n;r=right/m
    h=l+g+r-B
    b=-h*g-g*alpha*l-r*l*(alpha+beta)-r*g*beta
    c=g**2*alpha*l+r*l*alpha*g*(1+beta)
    disc=b*b-4*h*c
    tau=-.5*(b+np.copysign(np.sqrt(np.maximum(0.,disc)),b))
    with np.errstate(divide='ignore',invalid='ignore'):
        R=np.r_[tau/h,c/tau]
    keep=np.tile(disc>=0.,2)&np.isfinite(R)&(abs(R)>.02)
    L0,R0,g,left,right=[np.tile(v,2)[keep]for v in (l,r,g,left,right)]
    R=R[keep]
    ok=(abs(R)>7.3)&(abs(R-g)>7.3)&(abs(R)<950.)&(R*(R-g)>0.)
    l,r,g,left,right,R=[v[ok]for v in (L0,R0,g,left,right,R)]
    if not len(R):return None
    p=alpha/R;q=beta/(R-g)
    a=1-g*p;d=1-g*q;f=-p-q+g*p*q
    aa=a+r*f;bb=aa*l+g+r*d;dd=d+l*f
    u=(aa-A)/B;v=(dd-D)/B
    cur=np.stack([100*u/(n-1.),100/R,100/(R-g),100*v/(1.-m)],axis=1)
    ok=(abs(bb-B)<5.e-10)&(np.max(abs(cur),axis=1)<14.)
    if not any(ok):return None
    M=np.repeat(x[None,:],int(ok.sum()),axis=0)
    M[:,j-1:j+3]=cur[ok]
    M[:,11+j:14+j]=np.stack((left[ok],g[ok],right[ok]),axis=1)
    Q=np.stack((u,p,q,v),axis=1)[ok]
    pz=Q@np.array([1/n,1/n,1/m,1/m])-P[j-1:j+3]@w[j-1:j+3]
    return M,pz
def shortlist(b,x,j,I,top=8):
    old=b.glass.copy();new=G[I]
    out=proposals(x,old,new,j)
    if out is None:return []
    M,pz=out
    P,L,weights=system(x,old)
    target=matrix(P,L)
    picked=[]
    # Select both signs and a range of glass side thicknesses.
    for sign in (1,-1):
        valid=np.where(sign*M[:,j]>0.)[0]
        if not len(valid):continue
        few=valid[np.argsort(abs(pz[valid]))[:25]]
        score=[chromatic(M[u],new,b.face)+abs(pz[u])*5000 for u in few]
        b.glass=new
        viable=[]
        for p0 in np.argsort(score)[:top]:
            idx=few[p0];y=M[idx]
            a,d,t=system(y,new)
            err=vmax(matrix(a,d)-target)
            track=abs(y[12:23].sum()-x[12:23].sum())
            if err>1.e-8 or track>1.e-9:continue
            value=coarse(b,y,(3,8))
            if not np.isfinite(value):continue
            stats=dict(gap=j,sign=sign,rough=value,defocus=float(score[p0]),petzval=float(pz[idx]),matrix=err,track=float(track),
                       concentricity=float(abs(100/y[j]-100/y[j+1]-y[12+j])))
            viable.append((y,stats))
        b.glass=old
        if viable:picked.append(min(viable,key=lambda u:u[1]['rough']))
    return picked
def prepare(key='f4c',tag='f4shellA',count='6',limit='150'):
    b,x=geometry(key);rows=[];xs=[];hist=[]
    for j in [1,3,5,7,9]:
        options=pair_options(b,j,int(count))
        begin=len(rows);variants=0
        for ids,reason in options.items():
            group=shortlist(b,x,j,np.array(ids,dtype=int))
            for u,d in group:
                d.update(ids=list(map(int,ids)),origin=reason)
                rows.append(d);xs.append(u)
            variants+=bool(group)
        item=dict(j=j,options=len(options),finite=variants,signs=len(rows)-begin)
        hist.append(item)
        print(j,item,'best',min((v['rough']for v in rows[begin:]),default=None),flush=True)
    assert rows
    ranking=sorted(range(len(rows)),key=lambda i:rows[i]['rough'])
    starts=[]
    for j in (1,3,5,7,9):
        for sign in (-1,1):
            z=[idx for idx in ranking if rows[idx]['gap']==j and rows[idx]['sign']==sign]
            starts.extend(z[:7])
    for i in ranking:
        if i not in starts:starts.append(i)
        if len(starts)>=int(limit):break
    print('starts',len(starts),'all',len(rows),'eval',b.count,flush=True)
    np.savez('runs/'+tag+'.npz',x=np.stack(xs))
    write(tag,dict(key=key,rows=rows,starts=starts,hist=hist,evals=b.count))
def run(tag='f4shellA',letter='a'):
    rec=json.loads(Path('runs/'+tag+'.json').read_text())
    b,x=geometry(rec['key'])
    shapes=np.load('runs/'+tag+'.npz')['x']
    dest=tag+letter
    best=1.;rows=[];out=[]
    for i,idx in enumerate(rec['starts']):
        d=rec['rows'][idx]
        b.glass=G[d['ids']]
        y,r=trial(b,shapes[idx])
        rows.append(dict(idx=idx,result=r));out.append(y)
        if r.get('stage')==2 and r['rms']<best:
            best=r['rms']
            print('best',i,idx,short(r),[names[k]for k in d['ids']],flush=True)
        if i%20==19 or i+1==len(rec['starts']):
            print('progress',i+1,len(rec['starts']),best,b.count,flush=True)
            np.savez('runs/'+dest+'.npz',x=np.stack(out))
            write(dest,dict(anchor=tag,rows=rows,evals=b.count))
if __name__=='__main__':dict(prepare=prepare,run=run)[sys.argv[1]](*sys.argv[2:])
