"""Match two finite-ray panels on the full discrete cross product.
The GPU synthesises each one-glass element and its geometry sensitivities
before accessing any pair. Compare a paraxial join, the full canonical
differential, and the earlier profiled material-Hessian ranking.
"""
from r3_bridge import *
from gpu import cp,grids,optimize
from duty import pace
from base import NC
from hashlib import sha256


def digest(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


@lru_cache(None)
def module():
    text=Path('r3_bridge.cpp').read_text()+'\n'+Path('r3_bridge.cu').read_text()
    return cp.RawModule(code=text,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))


@lru_cache(None)
def pairs(rev):
    P=catalog()
    return P[len(P)//2*rev:len(P)//2*(1+rev)].copy()


def base_order(key):
    i=load(key)[1]
    return int(V[i[0]]>V[i[1]])


def group(key,mode,config=None,grid_id=12,scale=SCALE,eps=EPS):
    parameter=chart(key)if config is None else np.array(config,dtype=float)
    nodes=grid(grid_id)[0][1:-2].copy()
    n=len(nodes);R=9*n
    assert n*3<=32
    assert np.isclose(nodes[:,2].sum(),1.)
    u=cp.asarray(unique,dtype=cp.int32)
    gl=cp.asarray(G)
    outs=[cp.empty((len(G),d,R))for d in (32,80)]
    pp,ss,ww,aa=map(cp.asarray,(parameter,scale,nodes,ANGLES))
    fun=module().get_function('make_panels')
    for side in [0,1]:
        pace(cp)
        fun(((len(u)*R+127)//128,),(128,),(gl,u,np.int32(len(u)),pp,ss,ww,aa,np.int32(n),np.int32(side),
             np.int32(mode),np.float64(eps),outs[side]))
    return gl,pp,ss,ww,*outs,float(parameter[7])


def evaluate(T,P,reg=RIDGE,clip=3.,quart=.006,diag=False):
    gl,pp,ss,ww,L,H,f=T
    n=len(ww);B=len(P)
    assert P.dtype==np.int32 and P.flags.c_contiguous
    p=cp.asarray(P)
    gram=cp.empty((B,36));out=cp.zeros((B,22))
    pace(cp)
    module().get_function('gram_pairs')(((B+3)//4,),(128,),(p,np.int32(B),L,H,ww,np.int32(n),np.float64(f),gram))
    module().get_function('rank_pairs')(((B+63)//64,),(64,),(gl,p,np.int32(B),pp,ss,gram,
              np.float64(reg),np.float64(clip),np.float64(quart),out))
    return (out.get(),gram.get())if diag else out


def test():
    rows=[]
    for key in ('r3focus','r3split0','r3split1','r3match6_w0'):
        q=chart(key);z,index,s=load(key);rev=base_order(key)
        P=np.vstack([index,pairs(rev)[::48391]]).astype(np.int32)
        for mode in (0,1):
            t=group(key,mode)
            out,K=evaluate(t,P,diag=True)
            ix=cp.asarray(P)
            L,H=t[4][ix[:,0]].get(),t[5][ix[:,1]].get()
            delta=[]
            for j,i in enumerate(P):
                a,b,_,_,M=transfer(G[i],q,t[3].get(),mode)
                assert np.isfinite(M).all()==np.isfinite(K[j]).all()
                if np.isfinite(M).all():
                    e=np.max(abs(a-L[j].reshape(a.shape)))
                    h=np.max(abs(b-H[j].reshape(b.shape)))
                    d=np.linalg.norm(K[j]-M[np.tril_indices(8)])/(1+np.linalg.norm(M))
                    l=normal(M)
                    err=np.max(abs(out[j,1:11]-l)/(1.+abs(l)))
                    delta.append([e,h,d,err])
            e,h,d,err=np.max(delta,axis=0)
            print(key,mode,len(delta),'max',e,h,d,err,'best self',out[0,:4])
            assert e<1.e-7 and h<1.e-7 and d<3.e-6 and err<5.e-5
            rows.append(dict(key=key,mode=mode,compared=len(delta),queried=len(P),
                             front=e,rear=h,gram=d,step=err))
    Path('runs/r3bridge_gpucheck.json').write_text(json.dumps(rows,indent=2)+'\n')


def ordinary(key,top):
    from r3_metric import metric
    from r3_profbase import propose
    q,b,H=metric(key,cp,3)
    z,p,o,doc=propose(key,top,alternative=([q['energy']],b,H,0.,q['labels']))
    P=pairs(base_order(key))
    assert np.array_equal(p,P[o[:top]])
    return z,p,o[:top],doc


def proposals(tag,key,mode,top=512,grid_id=12,reg=RIDGE,clip=3.,quart=.006,config=None):
    t0=time.monotonic()
    P=pairs(base_order(key))
    q=chart(key)if config is None else np.array(config)
    assert top<=len(P)and top>=1
    a0=load(key)[1];target=load('r3focus')[1]
    doc=dict(tag=tag,reference=key,mode=mode,ordering=base_order(key),size=len(P),
             coefficient=reg,cap=clip,quartic=quart,shape=q.tolist(),grid=grid_id,
             count=top,hash=digest(P),device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    if mode<0:
        assert config is None
        z,p,idx,prev=ordinary(key,top)
        doc.update(prior=prev);aux={}
    else:
        T=group(key,mode,q,grid_id)
        n=len(T[3])
        rows=[];ix=[];scores=[]
        step=16384
        for j in range(0,len(P),step):
            part=P[j:j+step]
            out=evaluate(T,part,reg,clip,quart)
            order=cp.argsort(out[:,0])[:top]
            rows.append(out[order].get());ix.append(j+order.get());scores.append(out[:,0].get())
        val=np.concatenate(scores)
        good=np.isfinite(val)&(val<1.e29)
        assert int(good.sum())>=top
        first=np.concatenate(ix);tab=np.concatenate(rows)
        ranking=np.lexsort((first,tab[:,0]))[:top]
        idx=first[ranking];p=P[idx]
        a=tab[ranking]
        z=a[:,12:21].copy()
        assert len(np.unique(idx))==top and np.isfinite(z).all() and np.array_equal(a[:,0],val[idx])
        aux=dict(values=a)
        hit=np.flatnonzero((P==target).all(axis=1))
        rank=None
        if len(hit)and good[hit[0]]:rank=1+int(np.sum(val<val[hit[0]]))
        doc.update(valid=int(good.sum()),score_hash=digest(val),best=float(val[idx[0]]),
                incumbent_rank=rank,panel_samples=2*len(unique)*n*9,comparison_samples=len(P)*n*9)
    s=np.full(top,10,np.int32)
    assert (z[:,8]==FIXED-100.).all()or np.allclose(z[:,8],FIXED-100.,atol=2.e-12,rtol=0)
    z[:,8]=FIXED-100.
    doc.update(best_pair=[names[h]for h in p[0]],seconds=time.monotonic()-t0,
        known_pair_included=bool(np.any((p==target).all(axis=1))),orig_included=bool(np.any((p==a0).all(axis=1))),
        unique_front=len(np.unique(p[:,0])),unique_rear=len(np.unique(p[:,1])))
    print(tag,mode,doc['best_pair'],'known',doc.get('incumbent_rank'),doc['known_pair_included'],
                     'diversity',doc['unique_front'],doc['unique_rear'],'s',round(doc['seconds'],2))
    np.savez_compressed('models/'+tag+'_seeds.npz',z=z,i=p,s=s,id=idx,**aux)
    Path('runs/'+tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')
    return doc


def suite(tag='r3mb',key='r3split0',top=512):
    for k in (0,1,-1):
        proposals(tag+str(k if k>=0 else 2),key,k,top,12)


if __name__=='__main__':
    if sys.argv[1:2]==['test']:test()
    elif sys.argv[1:2]==['batch']:suite(*sys.argv[2:4],*map(int,sys.argv[4:]))
    else:proposals(*sys.argv[1:3],*map(int,sys.argv[3:6]),*map(float,sys.argv[6:]))

