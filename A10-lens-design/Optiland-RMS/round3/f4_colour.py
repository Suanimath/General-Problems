"""Apply a geometry-compensated chromatic search to alternative stop families.

The full pupil target equation and the active geometry are reevaluated for
each discrete nonlinear candidate. The lifted spectrum is only used for
ordering the trials, never for scoring a submitted prescription.
"""
from f4_branch import *
from collections import defaultdict
from itertools import combinations
def build_prober():
    txt=Path('runs/f4_branch.cpp').read_text()
    txt=txt.replace('T extra,T*out){','T extra,T*out,T*rays){')
    what='        add(ix,wt);add(iy,wt);'
    assert txt.count(what)==1
    txt=txt.replace(what,'''        *rays++=ix.v;*rays++=iy.v+ref;*rays++=wt;
        add(ix,wt);add(iy,wt);''')
    Path('runs/f4_chroma.cpp').write_text(txt)
    subprocess.run(['g++','-std=c++17','-DFAST','-march=native','-O3','-fno-math-errno','-fPIC','-shared',
               'runs/f4_chroma.cpp','-o','runs/f4_chroma.so'],check=True)
@lru_cache(None)
def prober():
    lib=ct.CDLL('runs/f4_chroma.so');lib.run.argtypes=[*library(True).run.argtypes,ct.c_void_p];return lib
def chroma(g):
    f,d,c=np.moveaxis(g,-1,0)
    return np.stack([10/(d-1),50*(f-c)/(d-1),1350*(.3*f-d+.7*c)/(d-1)],axis=-1)
def inverse(coords):
    a,b,p=np.moveaxis(coords,-1,0);n=10/a
    return np.stack([1+n*(1+p/1350+.70*b/50),1+n,1+n*(1+p/1350-.30*b/50)],axis=-1)
def transfer(x,g0,g1):
    y=x.copy()
    y[:12]*=np.repeat((g0[:,1]-1)/(g1[:,1]-1),2)
    y[12:23:2]*=g1[:,1]/g0[:,1]
    return y
def catalogue():
    g=json.loads(Path('glass.json').read_text())
    exc=set(json.loads(Path('excluded.json').read_text()))
    out={}
    for name,row in g.items():
        if name not in exc:out.setdefault(tuple(row),name)
    return np.array(list(out)),list(out.values())
G,names=catalogue();Z=chroma(G)
def probe(b,x,g,q):
    z=np.empty(62*26+N*N);quad=grid(*q,True);m=len(quad)
    p=np.r_[x,1.,float(b.home)].astype(float)
    rays=np.empty((5,m*3,3))
    assert g.flags.c_contiguous and g.shape==(6,3) and g.dtype==float
    ret=prober().run(p.ctypes.data,g.ctypes.data,quad.ctypes.data,m,b.face,1.,b.cfg['rim_extra'],z.ctypes.data,rays.ctypes.data)
    assert ret==len(z)
    raw=z[:62*26].reshape(62,26);s=raw[b.ix,0]-b.horizon[b.ix]
    rays[:,:,1]-=np.sum(rays[:,:,1]*rays[:,:,2],axis=1)[:,None]
    r=(rays[:,:,:2]*np.sqrt(2.e5*rays[:,:,2:3])).reshape(-1)
    assert abs(r@r-z[0])<1e-11
    return r,s
def anchor(key):
    cfg=read(key) if key!='s4' else read('f4c')
    cfg.update(cement=False,reserve=1.e-8,gap=1.e-8,rim_scale=1.,rim_extra=1.e-8,efl=49.50000001,fno=4.079999999)
    if key=='s4':
        cfg['slot']=10
        d=json.load(open('runs/f4stopA.json'))
        i=next(j for j,t in enumerate(d['records']) if t.get('final') and t['face']==4)
        x=np.load('runs/f4stopA.npz')['paths'][i]
    else:x=pack(cfg).astype(float)
    b=Branch(cfg)
    x=optimize(b,x,1.,FULL)
    print(key,b.face,'start',short(details(b,x,(16,64))))
    return b,x
def get_model(b,x,q=(8,20),h=2.e-6):
    g=b.glass.copy();coords=chroma(g)
    r,s=probe(b,x,g,q)
    def residual(z):
        u=shifted(x,np.r_[z[:N-2],0.,0.])
        new=inverse(coords+z[N-2:].reshape(6,3))
        y=transfer(u,g,new)
        p,t=probe(b,y,np.ascontiguousarray(new),q)
        return np.r_[p,t]
    grad=np.stack([(residual(d)-residual(-d))/(2*h) for d in np.eye(N-2+18)*h],axis=1)
    J=grad[:len(r)];A=grad[len(r):]
    a=np.where((s<.00005)&(~np.isin(np.arange(len(s)),[25,26])))[0]
    v,gg,c,AA,H=b.values(x,q)
    n=N-2
    assert np.max(abs(c-s))<1e-8 and abs(v-r@r)<1e-10
    diff=np.linalg.norm(J[:,:n].T@J[:,:n]*2-H[:n,:n])/np.linalg.norm(H[:n,:n])
    lam=multipliers(2*J[:,:n].T@r,A[a,:n])
    print('contacts',a,[b.names[i]for i in a],'prices',lam,'check',diff)
    assert diff<1.e-5
    return r,s,J,A,a
def projection(model,reg=.001,beta=1.e7):
    r,s,J,A,a=model
    k=N-2
    B=J[:,:k];D=J[:,k:]
    C=A[a,:k];E=A[a,k:]
    L=np.block([[B.T@B+reg*np.eye(k),-C.T],[-C,-np.eye(len(a))/beta]])
    Y=np.linalg.solve(L,np.vstack((-B.T@D,E)))[:k]
    P=D+B@Y
    P1=E+C@Y
    grad=2*r@P
    R=P.T@P+reg*Y.T@Y+beta*P1.T@P1
    return Y,grad,R
def deltas(b):
    I=np.array([np.flatnonzero((G==row).all(axis=1))[0]for row in b.glass])
    return I,Z[None,:,:]-Z[I,None,:]
def cost(I,d,g,R):
    moves=d[np.arange(6),I].reshape(len(I),18)
    return moves@g+np.sum(moves*(moves@R),axis=1)
def beam(first,d,g,R,K=96,depth=4):
    # Every one-material change is considered at each remaining position.
    bank=first[None,:];archive={}
    for level in range(depth):
        entries=[]
        for j in range(6):
            src=bank[bank[:,j]==first[j]]
            if not len(src):continue
            part=slice(3*j,3*j+3)
            h=d[j];base=cost(src,d,g,R)
            p=base[:,None]+(h@g[part]+np.sum(h*(h@R[part,part]),axis=1))[None,:]
            current=d[np.arange(6),src].reshape(len(src),18)
            p+=2*(current@R[:,part])@h.T
            p[:,first[j]]=np.inf
            idx=np.argpartition(p.ravel(),K-1)[:K]
            v,l=np.unravel_index(idx,p.shape)
            trial=src[v].copy();trial[:,j]=l
            entries.append(trial)
        if not entries:break
        keys=np.unique(np.vstack(entries),axis=0)
        scores=cost(keys,d,g,R)
        order=np.argsort(scores)
        for pos in order[:K]:archive[tuple(keys[pos])]=float(scores[pos])
        bank=keys[order[:K]]
    return archive
if __name__=='__main__'and sys.argv[1]=='build':build_prober()

def design(key='stop10',prefix='f4coA',width='140'):
    b,x=anchor(key);M=get_model(b,x)
    I,d=deltas(b);families=[]
    for reg,beta in [(1e-6,1e7),(2e-5,1e6),(.0003,1e5),(.002,500),(.006,.02),(.001,.005)]:
        y,g,R=projection(M,reg,beta)
        record=beam(I,d,g,R,int(width),5)
        order=sorted(record,key=record.get)
        for t,v in enumerate(order):
            D=d[np.arange(6),np.array(v)].reshape(-1)
            shift=y@D
            families.append((t,record[v],v,shift,reg,beta))
        print('reg',reg,beta,len(record),'best',float(M[0]@M[0]+record[order[0]]),[names[j]for j in order[0]])
    members={}
    for t,a,i,u,w,be in sorted(families,key=lambda q:q[:2]):
        members.setdefault(i,(a,u,t,w,be))
    y=np.array(list(members))
    val,sh,rank,reg,be=map(np.array,zip(*members.values()))
    print(prefix,'rows',len(y),'material branches',np.bincount((y!=I).sum(axis=1)))
    np.savez('runs/'+prefix+'.npz',x=x,ids=I,glass=b.glass,origin=key,g0=M[0]@M[0],candidates=y,
             shifts=sh,scores=val,ranks=rank,reg=reg,beta=be)
    write(prefix,dict(key=key,face=b.face,counts=len(y),original=plain(I),catalogue=len(G),
              raw_rms=float(np.linalg.norm(M[0])),optical=details(b,x,(16,64))))
def retry(b,x,base,g,dx,q=(5,10)):
    b.glass=g
    variants=[shifted(x,np.r_[dx,0.,0.]),x,shifted(x,np.r_[.5*dx,0.,0.])]
    best=np.inf;y=None
    for x1 in variants:
        z=transfer(x1,base,g)
        out=b.values(z,q)
        if out is not None:
            v,_,s,_,_=out
            c=v+2*np.sum(np.minimum(s,0.)**2)
            if c<best:best=c;y=z
    return y
def run(prefix='f4coA',first='0',last='32',letter='a'):
    data=np.load('runs/'+prefix+'.npz')
    origin=str(data['origin'])
    b,_=anchor(origin);x=data['x'];base=data['glass']
    assert np.array_equal(base,b.glass)
    start=int(first);end=min(int(last),len(data['candidates']))
    rows=[];ys=[];best=.18
    label=prefix+letter
    for j in range(start,end):
        ids=data['candidates'][j]
        row=dict(j=j,id=ids.tolist(),spectrum=[names[i]for i in ids],model=float(data['g0']+data['scores'][j]))
        y=retry(b,x,base,G[ids],data['shifts'][j])
        for stages,bound,n,m in [([(5,10,.6,.008,28),(6,14,12.,.02,26)],.195,7,16),
                                 ([(7,16,180.,.015,35),(8,20,3000.,.001,22)],.178,10,24),
                                 ([(10,26,2.e5,.01,32),(12,34,1.e6,.001,19)],0.,16,64)]:
            if y is None:break
            trial=optimize(b,y,1.,stages)
            if trial is None:break
            y=trial;p=details(b,y,(n,m))
            if p['status']!='ok':break
            row['grid']=n;row['rms']=p['rms'];row['margin']=p['margin']
            if p['rms']>bound or p['margin']<-.002:break
        rows.append(row);ys.append(np.full_like(x,np.nan)if y is None else y)
        if row.get('grid')==16 and row['rms']<best:
            best=row['rms'];print('best',prefix,j,best,row['margin'],row['spectrum'],flush=True)
        if (j-start+1)%16==0 or j+1==end:
            print('step',j+1,b.count,'best',best,'valid',sum('rms'in u for u in rows),flush=True)
            np.savez('runs/'+label+'.npz',y=np.stack(ys))
            write(label,dict(key=origin,face=b.face,first=start,rows=rows,evals=b.count,base=digest('runs/'+prefix+'.npz')))
if __name__=='__main__'and sys.argv[1] in ('design','run'):
    dict(design=design,run=run)[sys.argv[1]](*sys.argv[2:])
