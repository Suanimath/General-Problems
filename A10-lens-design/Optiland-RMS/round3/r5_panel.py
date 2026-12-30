"""Material proposals and controlled budgets for physical replays.
The library indices refer to the 1501 exact spectrum representatives.
"""
from r5_decode import *
import json
from q4_tune import tune,CPU
def oldsets():
    names=['p4gLeft','p4CapL','p4CapN']
    ids={tuple(i)for key in names for i in np.load('models/'+key+'.npz')['I']}
    return ids
def propose(a,k,t,cap,top):
    Q,X=terms(a,k);orders=[None,[1,5,4,2,3,0],[5,1,3,4,2,0],[4,5,1,2,0,3],[3,4,5,1,0,2]]
    order=orders[t%len(orders)]
    level=(.92,.77,.968,.85,0.)[t%5]
    v,e,info=decode(Q,X,cap,top,level,order,0,.0015,level!=0.)
    return a['library'][v],e,info

def filehash(key):
    return hashlib.sha256(Path('models/'+key+'.npz').read_bytes()).hexdigest()
def pool(tag='r5_static',count='108',cap='6400',top='96',types='0,1,2,4',src='p4rawPost'):
    a=sample(src);k=int(count);cap=int(cap);top=int(top);types=list(map(int,types.split(',')))
    key='runs/'+tag+'_parts'
    folder=Path(key);folder.mkdir(exist_ok=True)
    args=dict(tag=tag,k=k,cap=cap,top=top,types=types,src=src,archive=filehash(src),code=hashlib.sha256(Path('r5_decode.py').read_bytes()+Path('r5_decode.cpp').read_bytes()+Path(__file__).read_bytes()).hexdigest())
    data=[];info=[];t0=time.monotonic()
    for j in range(k):
        out=folder/('part%04d.npz'%j)
        if not out.exists():
            rows=[];aux=[]
            for t in types:
                m,e,q=propose(a,j,t,cap,top)
                q.update(mode=t,k=j)
                rows.append(np.column_stack([np.full(len(e),j),np.full(len(e),t),e,m]))
                aux.append(q)
            tmp=out.with_suffix('.tmp.npz')
            np.savez_compressed(tmp,rows=np.vstack(rows),extra=json.dumps(aux),args=json.dumps(args))
            tmp.replace(out)
        with np.load(out)as q:
            assert json.loads(str(q['args']))==args
            data.append(q['rows']);info.extend(json.loads(str(q['extra'])))
        if j%6==0:print(tag,j,a['meta'][j],np.sqrt(np.min(data[-1][:,2])),time.monotonic()-t0,flush=True)
    Z=np.vstack(data)
    pack_pool(tag,src,Z,dict(config=args,results=info))
def pack_pool(tag,src,Z,meta):
    anchors=Z[:,0].astype(int);rows=Z[:,1].astype(int);I=Z[:,3:].astype(int)
    prev=oldsets();Y={tuple(i)for i in I}
    recap={}
    for a in np.unique(rows):
        m=rows==a
        U={tuple(i)for i in I[m]}
        recap[str(a)]=dict(n=int(sum(m)),unique=len(U),new=len(U-prev),best=float(np.sqrt(Z[m,2].min())))
    np.savez_compressed('models/'+tag+'.npz',anchor=anchors,mode=rows,rank=Z[:,2],I=I,src=src)
    qc.save('runs/'+tag+'.json',dict(by_mode=recap,unique=len(Y),new=len(Y-prev),**meta))
    print('pool',tag,len(Y),len(Y-prev),recap,flush=True)

def warm(A,ix,I,maximum=2.,scale=1.):
    D=pr.V[I].reshape(len(ix),-1)-A['v'][ix,25:]
    z=A['x'][ix].copy()
    q=np.column_stack([D,np.ones(len(ix))])
    norm=np.sqrt(np.sum(D**2,axis=1))
    dx=np.einsum('ijk,ik->ij',A['N'][ix],q)
    t=np.linalg.norm(dx*qc.metric[qc.geoid],axis=1)
    jumps=dx*(scale*np.minimum(1.,maximum/np.maximum(t,1.e-10)))[:,None]
    z[:,qc.geoid]+=jumps
    z[:,25:]=qc.h[I].reshape(len(ix),18)
    return z,t,norm

def rank_select(a,p,d,n,exclude,variant='balanced',max_material=1):
    k=p['anchor'];I=p['I'];order=np.argsort(p['rank'],kind='stable')
    seen={};visits={};out=[]
    for v in order:
        if not d[v]or tuple(I[v])in exclude:continue
        key=tuple(I[v]);group=k[v]
        if seen.get(key,0)>=max_material:continue
        if (key,group)in seen:continue
        seen[key]=seen.get(key,0)+1;seen[key,group]=1
        b=visits.get(group,0)if variant=='balanced'else 0
        visits[group]=b+1;out.append((b,int(v)))
    return np.array([v for b,v in sorted(out,key=lambda o:(o[0],p['rank'][o[1]]))[:n]],int)
def combine(src,dst,n='320',baseline='old',exclude='0',variant='balanced',scale='1.',maximum='1.8',modes=''):
    srcs=src.split(',');pk=[];tags=[]
    for s in srcs:
        t=dict(np.load('models/'+s+'.npz'));h=t['mode']
        for mode in np.unique(h):
            if modes and str(mode)not in modes.split(','):continue
            pk.append((t,h==mode,s+'-'+str(mode)))
    a=sample(str(pk[0][0]['src']))
    if baseline=='old':
        b=dict(np.load('models/p4gLeft.npz'));pk.append((b,np.ones(len(b['I']),bool),'prior-Gibbs'))
    chosen=[];prev=oldsets() if int(exclude) else set()
    for p,d,tag in pk:
        if tag=='prior-Gibbs':prev=set()
        assert str(p['src'])==str(pk[0][0]['src'])
        j=rank_select(a,p,d,int(n),prev,variant)
        if len(j)==0:raise ValueError(tag+' empty')
        z=p['I'][j];k=p['anchor'][j];x,t,norm=warm(a,k,z,float(maximum),float(scale))
        print(tag,len(j),np.min(np.sqrt(p['rank'][j])),np.median(t),len(np.unique(k)),flush=True)
        chosen.append(dict(x=x,prior=a['x'][k],I=z,anchor=k,rank=p['rank'][j],travel=t,diff=norm))
        tags.append(tag)
    m=min(len(t['I'])for t in chosen)
    p={k:np.concatenate([y[k][:m]for y in chosen])for k in chosen[0]}
    arm=np.repeat(np.arange(len(chosen)),m)
    np.savez_compressed('models/'+dst+'.npz',**p,arm=arm,names=tags,src=src)
    qc.save('runs/'+dst+'.json',dict(size=len(arm),unique=len(np.unique(p['I'],axis=0)),new=len({tuple(i)for i in p['I']}-oldsets()),
        n=m,variant=variant,exclude=exclude,baseline=baseline,names=tags,scale=scale,maximum=maximum,src=src,digest=filehash(dst)))
    print('panel',dst,m,tags,len(np.unique(p['I'],axis=0)),flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
