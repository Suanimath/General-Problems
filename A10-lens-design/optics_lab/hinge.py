"""E4–E6 principal-plane inversion using exact length, optional Petzval.

All scoring, roots, spectrum sampling, re-optimization and ranking use CUDA.
The W6 independent disk reader alone is used to promote a raw design.
"""
from contextlib import chdir
from pathlib import Path

from .optics import cp, module, launch, dump, require, pulse
from .wide_search import W, REF, REPORT, audit, review, lens_bytes
from .cli import catalog
from .swap import _catalog
import w6audit
from w6gpu import NV, NZ, get, unpack, upload, lens
from w6fit import Fit

STATS=('unused','power_no_root','length_no_root','singular','center','cap',
       'edge','closure','survivors')
COLS=('rank','delta_P','delta_M','delta_T','focal_color','shape',
      'center_violation','edge_violation','cap','max_movement','p','q')
TILE=8192
CHI='MISC:Rubin-grey'


def _draw(i,seed,n):
    # Independent mixed binary permutations of the sample index.
    u=i+cp.uint32(seed)
    u=(u^(u>>cp.uint32(16)))*cp.uint32(0x7feb352d)
    u=(u^(u>>cp.uint32(15)))*cp.uint32(0x846ca68b)
    return ((u^(u>>cp.uint32(16)))%cp.uint32(n)).astype(cp.int32)


def _finite(x):
    return dump(cp.where(cp.isfinite(x),x,-1.))


class Joint:
    def __init__(self,src):
        self.anchor=src.read(W/'runs/w6blank2.best.json')
        self.baseline=src.read(REPORT)
        self.seed=upload(lens(self.anchor))
        self.model=src.model('wide',REF)
        self.total=src.plan('wide',REF).total
        glass=catalog(src,'wide')
        bulk=src.read(W/'runs/bulk_power.json')['known']
        key,gid,table,self.meta=_catalog(module('matrix.cuh','swap.cu'),glass,bulk)
        self.names=[key[i] for i in dump(gid)]
        self.tab=table
        n=table[:,1]
        self.origin=cp.asarray([self.names.index(k) for k in self.anchor['glass']],cp.int32)
        spectra=cp.column_stack((self.seed[37:61].reshape(8,3),self.seed[61:85].reshape(8,3)))
        require(cp.abs(spectra-self.tab[self.origin])<1.e-11,'catalog drift')
        radius=self.baseline['mechanical_radius']
        self.radii=cp.asarray(radius[:6]+radius[5:],cp.float64)
        if self.radii.shape!=(16,):raise ValueError('expected 15 physical faces')
        self.mod=module('matrix.cuh','hinge.cu')
        self.pool={}
        for slot,lo,hi in ((1,1.46,2.1),(3,1.482,1.566),(5,1.46,1.86),(6,1.46,2.11)):
            allowed=(n>lo)&(n<hi)&(table[:,3:].max(1)<.012)
            if slot==3:allowed&=(cp.abs(table[:,:3]-spectra[2,:3]).max(1)>1.e-9)
            self.pool[slot]=cp.where(allowed)[0].astype(cp.int32)
            if len(self.pool[slot])<2:raise ValueError('empty catalog pool')

    def prepare(self,sample,material):
        ids=cp.broadcast_to(self.origin,(len(sample),8)).copy()
        ids[:,4]=self.names.index(material)
        for slot,seed in ((1,982451653),(3,524287),(5,12582917),(6,6700417)):
            z=self.pool[slot]
            i=_draw(sample,seed,len(z))
            # One family reproduces the original external glasses.
            gate=_draw(sample,2147483647,16)
            move=((gate & (1,2,4,8)[(1,3,5,6).index(slot)])!=0)
            ids[:,slot]=cp.where(move,z[i],self.origin[slot])
        return ids

    def solve(self,ids,offset,mode,flags):
        M=4*len(ids)
        meta=cp.empty((M,12),cp.float64)
        states=cp.empty((M,NV),cp.float64)
        launch(self.mod,'hinge',(M+127)//128,128,self.seed,self.tab,ids,
               self.radii,self.total,len(ids),offset,mode,flags,meta,states)
        pulse()
        return meta,states

    def calibrate(self):
        rows=[]
        for mode in (-2,-1):
            counts=cp.zeros(9,cp.uint64)
            data,_=self.solve(self.origin[None,:],0,mode,counts)
            ok=(data[:,0]<1.e60)&(data[:,9]<2.e-8)&(cp.abs(data[:,1])<1.e-10)
            require(cp.any(ok)&(counts[7]==0),'failed recovery of original lengths and powers')
            rows.append(dict(flags=dump(counts),closest=dump(data[ok])))
        return dict(rows=rows,fields=COLS,counts=STATS,catalog=self.meta)

    def poolscan(self,material,tiles):
        modes=(0,1)
        hist=cp.zeros((2,9),cp.uint64)
        selected=[[],[]]
        for k in range(tiles):
            batch=cp.arange(TILE,dtype=cp.uint32)+cp.uint32(k*TILE)
            ids=self.prepare(batch,material)
            for a in modes:
                info,x=self.solve(ids,k*TILE,a,hist[a])
                # Keep four interleaved optima per tile quarter, rejecting
                # nonphysical roots before any material or state is dereferenced.
                val=info[:,0].reshape(16,-1)
                choose=cp.arange(16)*(len(info)//16)+cp.argmin(val,axis=1)
                choose=choose[info[choose,0]<1.e60]
                selected[a].append((x[choose],ids[choose//4],info[choose]))
        require((hist.sum(1)==4*tiles*TILE)&(hist[:,7]==0),'closure rejection in scan')
        return [tuple(cp.concatenate(col) for col in zip(*rows)) for rows in selected],dump(hist)


def _initial(eng,work):
    states,ids,meta=work
    if not len(states):return None
    new=cp.empty_like(states)
    z=cp.empty((len(states),NZ),cp.float64)
    eng.K('init0',(len(states),),1,states,new,z)
    require(cp.abs(new[:,15]-states[:,15])<1.e-8,'d-line chart inconsistency')
    eng.K('setguide',(1,),1,2)
    chunks=[]
    for i in range(0,len(new),48):
        r,c,q=eng.evaluate(new[i:i+48])
        chunks.append(q)
        pulse()
    q=cp.concatenate(chunks)
    live=(q[:,11]==0.)&(q[:,12]>0.)&cp.isfinite(q).all(1)
    merit=q[:,8]+.05*cp.minimum(q[:,10],0.)**2
    order=cp.argsort(cp.where(live,merit,cp.inf))
    top=order[live[order]][:6]
    return new[top],ids[top],meta[top],dict(offers=len(new),traceable=dump(live.sum()),
                   chosen=dump(top),initial=_finite(q[top]),coordinates=dump(meta[top]))


def _fit(eng,tab,names,state,ids):
    labels=[[names[i] for i in row] for row in dump(ids)]
    eng.check(state,labels,names,tab)
    record=dict(ids=labels,starts=dump(state),steps=[])
    for guide,iterations,radius,damping,floor in (
            (2,18,.55,1.e-5,1.e-8),(1,15,.45,3.e-7,2.e-10),(0,42,.35,3.e-8,1.e-13)):
        eng.K('setguide',(1,),1,guide)
        best,bq,log=eng.epoch(state,iterations,radius,damping,floor)
        record['steps'].append(dict(guide=guide,iterations=iterations,
                evaluations_per_design=iterations*(eng.ns+10),
                last=_finite(log[-1]),best=_finite(bq)))
        print('steps',guide,iterations,'merit',_finite(bq[:,8]),'slack',_finite(bq[:,10]),flush=True)
    eng.check(best,labels,names,tab)
    record.update(best=_finite(best),valid_merit=dump(cp.isfinite(bq).all(1)))
    return best,bq,record


def experiment(cmd,src,save):
    use={'hinge1':(CHI,24),'hinge2':('SUMITA:K-PSFn1',20),
         'hinge3':('SCHOTT:N-SF66',20),'hinge4':('SCHOTT:SF66',20)}
    material,tiles=use[cmd]
    scan=Joint(src)
    save('hinge_selfcheck',scan.calibrate())
    pool,hist=scan.poolscan(material,tiles)
    summary=dict(material=material,tiles=tiles,tile=TILE,counts=STATS,histogram=hist,
                 columns=COLS,selectors=['free_P','matched_P'],stages=[])
    print('histogram',material,hist,flush=True)
    save('hinge_counts',summary)
    with chdir(W):fit=Fit('fine',(7,9,6,8),16)
    for arm,row in enumerate(pool):
        start=_initial(fit,row)
        if start is None:
            summary['stages'].append(dict(offers=0))
            continue
        states,ids,info,stats=start
        summary['stages'].append(stats)
        save('hinge_pilot'+str(arm),stats)
        print('launch arm',arm,len(states),stats['traceable'],flush=True)
        if not len(states):continue
        best,bq,rep=_fit(fit,scan.tab,scan.names,states,ids)
        live=(bq[:,11]==0.)&(bq[:,10]>=-1.e-8)&(bq[:,12]>0.)&(bq[:,8]<.1)&cp.isfinite(bq).all(1)
        top=cp.argsort(cp.where(live,bq[:,8],cp.inf))
        top=top[live[top]][:2]
        rep.update(dense_index=dump(top))
        save('hinge_fit'+str(arm),rep)
        if not len(top):continue
        dense=fit.assess(best[top],bq[top],[256,512])
        save('hinge_full'+str(arm),dense)
        stats['dense']=dense
        ref=cp.asarray([scan.baseline[k]['score'] for k in ('grid256','grid512')],cp.float64)
        scores=cp.asarray(dense['values'],cp.float64)[:,:,0]
        good=cp.asarray(dense['ok'])&(scores<ref[None]-1.e-12).all(1)
        if not cp.any(good).item():continue
        win=int(top[cp.argmin(cp.where(good,scores[:,0],cp.inf))].item())
        candidate=dict(unpack(get(best[win])),glass=rep['ids'][win],physical_stop=True,
                       stop_surface=5,air34=False,profile='reference')
        label='hinge'+str(arm)
        save(label+'.state',candidate)
        disk=w6audit.Engine(fft_check=True)
        path=Path('models')/(label+'.optiland.json')
        with chdir(W):blob=lens_bytes(candidate,label,disk)
        with path.open('xb') as f:f.write(blob)
        stats['replay']=review(src,path,disk,label,save,scan.baseline)
    return summary
