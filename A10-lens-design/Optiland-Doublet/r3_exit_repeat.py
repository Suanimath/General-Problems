"""Second complete pass. Different ray order, cuts and subdivision rule.
Store all decisions in a replayable indexed tree, including all eliminated
children. The verifier works in the locked CPU environment without CuPy.
"""
from r3_sensor import *


class Reverse(Sensor):
    def nodes(self,rays):
        if rays not in self.pts:
            assert rays in [64,128,256,512,1024]
            rings=np.arange(15,-1,-1)
            step=1024//rays
            idx=rings[:,None]*64+((np.arange(63,-1,-step)[None,:]+3-7*rings[:,None])%64)
            assert len(np.unique(idx))==rays
            self.pts[rays]=cp.asarray(self.all[idx.ravel()])
        return self.pts[rays]


class Tree:
    def __init__(self,dev,tag):
        self.t0=time.monotonic();self.dev=dev
        self.history=[];self.files={};self.prefix='runs/'+tag
        self.ids=np.arange(len(dev.P)//2,dtype=np.int64)
        self.Q=None
    def record(self,j,role,call,split=False,**opt):
        key='s%02d'%len(self.history)
        raw,prior=self.ids,self.Q
        if split:
            w=prior[:,:,1]-prior[:,:,0]
            k=(w[:,1]>.026*w[:,0]/.0002).astype(int)
            self.files[key+'_split']=k.astype(np.int8)
            raw,prior=divide(raw,prior,k)
        out=call(raw,prior,**opt)
        ids,X,code=out[:3]
        assert np.array_equal(ids,raw[code==0]) and np.all(code>=0)and np.all(code<=127)
        if prior is not None:
            w=prior[code==0]
            assert (X[:,:,0]>=w[:,:,0]).all()and (X[:,:,1]<=w[:,:,1]).all()
        self.files[key+'_codes']=code.astype(np.int8)
        self.files[key+'_boxes']=X
        row=log(self.dev,j,role,ids,X,code,raw,self.t0,opt)
        row.update(key=key,split=split)
        self.history.append(row)
        self.ids,self.Q=ids,X
    def write(self,regression,depth):
        dev=self.dev;tag=self.prefix
        np.savez_compressed(tag+'_tree.npz',**self.files)
        np.savez_compressed(tag+'.npz',ids=self.ids,boxes=self.Q,pairs=dev.P[self.ids])
        doc=dict(stride=1,depth=depth,base=0,reference=dev.key,known=dev.known.tolist(),
                 completed=self.history[-1]['depth'],reference_index=dev.ref_j,
                 shape=dev.X[:5].tolist(),threshold=LIMIT,log=self.history,
                 omitted_reverse=len(dev.P)//2,regression=regression,
                 pupil_hash=digest(dev.all),catalog_hash=digest(G[unique]),pair_hash=digest(dev.P),
                 tree_hash=sha256(Path(tag+'_tree.npz').read_bytes()).hexdigest(),
                 device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
        Path(tag+'.json').write_text(json.dumps(doc,indent=2)+'\n')


def run(tag='r3repeat',depth=19):
    dev=Reverse()
    test=check_center(dev)
    tree=Tree(dev,tag)
    tree.record(0,'cover',dev.test,False,cuts=7,level=9)
    tree.record(0,'meridian',dev.test,False,cuts=2,level=16,name='axismerit')
    for j in range(depth+1):
        if j:tree.record(j,'cover',dev.test,True,cuts=3,level=6)
        rays,fields=[(64,2),(64,3),(128,3),(512,3)][j]if j<4 else (1024,3)
        tree.record(j,'sensor',dev.image,rays=rays,fields=fields)
    tree.write(test,depth)


if __name__=='__main__':run(*sys.argv[1:2],*map(int,sys.argv[2:]))

