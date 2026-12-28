"""Concentrate a 128-evaluation full-resolution quota on 16, 4 and 1 candidates."""
from r3_physical import *
import r3_ladder as ladder
import r3_fastpupil as fp
from r3_colour_gpu import bind
from r3_gapwindow import reference


def finish(x,g,option):
    assert x.shape==(16,9)and g.shape==(16,2,3)and option in (0,1,2,3)
    if option>=2:x[:,8]=1.-2.e-10
    stages=((16,2),(4,6),(1,51))if option%2 else((16,7),)
    assert sum(m*(1+j)for m,j in stages)==128
    keep=np.arange(16)
    data={}
    for i,(m,j)in enumerate(stages):
        assert len(keep)==m
        ids=cp.asarray(keep)
        z=cp.ascontiguousarray(x[ids])
        y=fp.flow(z,cp.ascontiguousarray(g[ids]),j,0,1500.,1.e-8,.08)
        x[ids]=z
        loss=y[:,9].get()
        data['keys'+str(i)]=keep
        data['merit'+str(i)]=loss
        if i+1<len(stages):
            new=stages[i+1][0]
            best=np.argsort(loss,kind='stable')[:new]
            assert np.max(loss[best])<1.e16
            keep=keep[best]
    return data


def reconstruct(prefix,code):
    f=Path('runs/'+prefix+'_'+code+'.npz')
    d=read(f.with_suffix('.json'))
    assert d['file']==sha256(f.read_bytes()).hexdigest()and d['setting']=='4n'
    assert d['identity']==read('runs/r3quotaCheck.json')['identity']
    assert d['limits']==[9767,1930,597,80,16]and sum(d['parts'])==6479784
    d['kernel']=d['identity']['physics']
    d['budget']=dict(slots=d['parts'],total=sum(d['parts']))
    P=reference()
    if d['order']:P=P[:,::-1].copy()
    assert d['pairs']==sha256(P.tobytes()).hexdigest()
    with np.load(f)as v:
        c,h,live=v['merit'],v['v'],v['live']
        sel=np.argsort(np.where(live,c+np.maximum(0.,h)**2*1.e4,np.inf),kind='stable')[:16]
        pairs=P[v['index'][v['kept2'][sel]]]
        return d,dict(sel=sel,pre=v['dense'][sel].copy(),pair=pairs,c=c[sel],v=h[sel],live=live[sel])


rank=bind(ladder.rank,finish=finish)
run=bind(ladder.run,rank=rank,reconstruct=reconstruct)


if __name__=='__main__':run(*sys.argv[1:])

