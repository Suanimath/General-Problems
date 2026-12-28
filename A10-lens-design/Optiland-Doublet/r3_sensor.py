"""Certified truncation of the final spherical image. One shared sensor.
Only the last step with all fields and all pupil points compares the complete
quadrature to the threshold. Earlier steps lower-bound it by subsets."""
from r3_meridian import *


@lru_cache(None)
def sensor():
    src=Path('r3_box.cu').read_text().split('extern ')[0]+'\n'
    src+='\n'.join(Path(t).read_text()for t in ['r3_exit.cu','r3_meridian.cu','r3_sensor.cu'])
    mod=cp.RawModule(code=src,options=('--std=c++17','--fmad=false','--prec-div=true','--prec-sqrt=true'))
    return mod.get_function('sensors'),mod.get_function('ellipse')


class Sensor(Exit):
    def __init__(self,key='r3focus',dr=0.,chunk=2048):
        super().__init__(key,dr,chunk)
        self.all=pupil()[0]
        self.pts={}
    def nodes(self,rays):
        if rays not in self.pts:
            # Always retain original weights. Divide into disjoint rings and
            # choose complete angular orbits, with staggered origins.
            assert rays in [16,32,64,128,256,512,1024]
            groups=16 if rays>=64 else rays//4
            ring=(8+np.arange(groups)*(16//groups))%16
            jump=64*groups//rays
            az=(np.arange(0,64,jump)[None,:]+(ring[:,None]*5)%jump)%64
            idx=(ring[:,None]*64+az).ravel()
            assert len(np.unique(idx))==rays
            self.pts[rays]=cp.asarray(self.all[idx])
        return self.pts[rays]
    def image(self,idx,Q,rays=64,fields=2,save=False):
        top,bot=sensor()
        samples=self.nodes(rays)
        groups=min(self.chunk,max(96,262144//(fields*rays)))
        stats=[];blocks=[];codes=[];detail=[]
        num=64 if rays<=64 else 128
        for offset in range(0,len(idx),groups):
            sl=slice(offset,offset+groups)
            p=cp.asarray(self.P[idx[sl]]);n=len(p)
            q=cp.ascontiguousarray(cp.asarray(Q[sl]))
            M=cp.zeros((n,fields,11,2));info=cp.full((n,fields),-9,dtype=cp.int32)
            status=cp.full(n,-9,dtype=cp.int32);values=cp.zeros((n,2))
            raw=(self.x,self.glass,p,np.int32(n))
            pace(cp)
            top((n*fields,),(num,),(*raw,self.ang,self.rad,q,samples,np.int32(rays),np.int32(fields),M,info))
            bot(((n+127)//128,),(128,),(*raw,q,np.int32(fields),M,info,status,values))
            codes.append(status.get());stats.append(values.get());blocks.append(q.get())
            if save:detail.append(M.get())
        code=np.concatenate(codes)
        if np.min(code)<0:raise ArithmeticError((short(code),idx[code<0][:8]))
        out=np.concatenate(blocks)
        alive=code==0
        assert np.all(np.isfinite(out[alive]))and np.all(out[alive,:,0]<=out[alive,:,1])
        return idx[alive],out[alive],code,np.concatenate(stats),np.concatenate(detail)if save else None


def check_center(dev):
    q=np.repeat(dev.known[None,:,None],2,axis=2)
    out=dev.image(np.array([dev.ref_j]),q,1024,3,True)
    ids,Q,code,vals,info=out
    print('center code',code,'bounds',vals)
    assert code[0]==0 and len(ids)==1
    E=info[0].sum(axis=0)
    e=E.mean(axis=1)
    # Constant term at the center must exactly enclose the score (allowing
    # for the relaxed opposite-azimuth pairing of the axial part).
    x=-1./report(dev.key)['prescription']['surfaces'][-1]['radius_mm']
    actual=report(dev.key)['score']
    prediction=2500.*e[0]/(9.*x*x)
    summ=2500.*E[0]/(9.*x*x)
    print('nominal',actual,'fixed sensor expansion',prediction,'interval',summ)
    assert abs(prediction-actual)<1.e-8 and vals[0,0]<=actual+1.e-9
    return dict(actual=actual,predicted=prediction,interval=summ.tolist(),bounds=vals[0].tolist())


def read0(name,dev,stride=1):
    src=np.load('runs/'+name+'.npz')
    ids,Q=src['ids'],src['boxes']
    assert np.array_equal(src['pairs'],dev.P[ids])
    hit=ids==dev.ref_j
    sel=np.union1d(np.arange(len(ids))[::stride],np.flatnonzero(hit))
    dev.check(ids[sel],Q[sel])
    return ids[sel],Q[sel]


def go(source,tag,stride,depth,base=0):
    t0=time.monotonic()
    dev=Sensor()
    info=check_center(dev)
    ids,Q=read0(source,dev,stride)
    hist=[];origin=digest(ids);flag=[]
    for j in range(base,base+depth+1):
        if j>base:
            w=Q[:,:,1]-Q[:,:,0]
            # As y changes, off-axis skew rays can have much larger variation
            # than axial rays. Avoid subdivisions of the small power span
            # until y is somewhat localised.
            sel=(w[:,1]>.018*w[:,0]/.0002).astype(int)
            raw,prior=divide(ids,Q,sel)
            ids,Q,status=dev.test(raw,prior,cuts=2,level=3)
            hist.append(log(dev,j,'cover',ids,Q,status,raw,t0))
        raw=ids
        rays,fields=(32,2)if j<4 else (64,2)if j<7 else (128,3)if j<10 else (512,3)if j<13 else (1024,3)
        if j<5 and len(ids)<3000:rays=64
        if stride==1:
            rays,fields=([(32,2),(64,3),(256,3),(512,3)][j] if j<4 else (1024,3))
        ids,Q,code,score,_=dev.image(raw,Q,rays,fields)
        ti=np.quantile(score[:,0],[0.,.1,.5,.9,1.]).tolist()
        hist.append(log(dev,j,'sensor',ids,Q,code,raw,t0,dict(rays=rays,fields=fields,lower=ti)))
        if j%2==0:
            k='runs/'+tag+'_partial.npz'
            np.savez_compressed(k,ids=ids,boxes=Q,pairs=dev.P[ids])
        if len(ids)>390000 or stride>1 and len(ids)>25000:break
    np.savez_compressed('runs/'+tag+'.npz',ids=ids,boxes=Q,pairs=dev.P[ids])
    header=dict(inputs=source,stride=stride,depth=depth,base=base,completed=j,reference=dev.key,
          known=dev.known.tolist(),shape=dev.X[:5].tolist(),threshold=LIMIT,log=hist,
          initial_hash=origin,regression=info,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/'+tag+'.json').write_text(json.dumps(header,indent=2)+'\n')
    Path('runs/'+tag+'_partial.npz').unlink(missing_ok=True)


if __name__=='__main__':go(*sys.argv[1:3],*map(int,sys.argv[3:]))

