"""Optional post-ranking optical replay. No prescription files or competition scores."""
from dataclasses import replace
from importlib import import_module
from pathlib import Path

from .optics import cp, dump, pulse, require
from .paraxial import LocalABCD
from .contrast import _compare
from .spot import _grid, GRIDS


class WideReplay:
    """Reuse the project's W6 kernels on device-resident rows, without a file round trip."""

    def __init__(self):
        engine=import_module('Optiland-WideAngle.w6audit').Engine
        self.e=engine(extra_kernels=Path(__file__).with_name('w6front.cu').read_text())

    def _prepare(self,lens,alpha):
        n=len(lens.rows)
        if not 2<=n<=17:raise ValueError('W6 supports 2–17 interfaces')
        require(lens.declared>0.,'W6 requires explicit radial apertures')
        # W6 Input is 4 scalars followed by n packed Row descriptors.
        p=cp.zeros(4+18*17,cp.float64)
        p[0]=n;p[1]=lens.stop;p[2]=2.*lens.radius
        r=lens.rows
        p[3]=r[:,1].sum()
        a=p[4:].reshape(17,18)[:n]
        a[:,0]=cp.where(r[:,0]==0.,cp.inf,1./cp.where(r[:,0]==0.,1.,r[:,0]))
        a[:,1]=r[:,1]
        a[:,2]=lens.declared
        a[1:,3]=cp.cumsum(r[:-1,1])
        a[:,4]=cp.asarray([name is not None for name in lens.names],dtype=cp.float64)
        a[:,5:8]=r[:,3:]
        a[:,8:11]=alpha
        return p

    def __call__(self,lens,alpha):
        engine=self.e
        p=self._prepare(lens,alpha)
        engine.geometry(p,True)
        guard=cp.empty(15,cp.float64)
        engine.call('geometry_only',(1,),engine.store,guard)
        pulse()
        keys=('input','mechanics','rays','apertures','distortion','efl','f_number',
              'fine_signed_distortion','min_margin','failed_rays','geometry_ray_calls',
              'min_edge','min_pair','min_cap','min_flight')
        if not cp.isfinite(guard).all().item():
            return dict(stage='nonfinite W6 geometry',integrated=False),None,None
        result=dict(stage='W6 geometric screen',geometry=dict(zip(keys,dump(guard))),integrated=False)
        if not (guard[:5]==1.).all().item():return result,None,None
        waves=[engine.wave(256),engine.wave(512)]
        m=engine.metrics
        m.data.memset(0,m.nbytes)
        engine.call('report',(1,),engine.store,*waves,m,1)
        pulse()
        result.update(stage='W6 dual-grid',ray_calls=dump(m[42]),failed=dump(m[41]))
        if not (m[55]==1.).item():return result,None,None
        states=[]
        for q in waves:
            require(cp.isfinite(q),'nonfinite complex OTF')
            rows=q[24:216].reshape(4,3,2,8).transpose(0,2,1,3).reshape(8,3,8)
            z=rows[:,:,:2].mean(axis=1)
            mtf=cp.hypot(z[:,0],z[:,1])
            require((cp.abs(mtf-q[1:9])<1.e-11)&
                    (cp.abs(((1.-mtf)**2).mean()-q[0])<1.e-12),'W6 replay score closure')
            terms=cp.stack((q[11],q[10]-q[11],q[0]-q[10]))
            states.append((rows,mtf,terms,q[0],q[9]))
        scores=cp.stack([q[0] for q in waves])
        result.update(integrated=True,diagnostic_scores=dump(scores),max_mtf_delta=dump(m[53]),
                      min_bulk=dump(cp.stack([q[9] for q in waves])),
                      mtf_TS=dump(cp.stack([s[1] for s in states])))
        return result,scores,states


def _geometric(lens,task):
    plan=LocalABCD(lens.rows)
    require(cp.abs(plan.total[1,1,0])>1.e-12,'afocal d line')
    grids=[]
    costs=[]
    terms=[]
    for setting in GRIDS:
        g,device=_grid(lens,plan,task,None,None,setting)
        opt=g['fixed_sensor']
        info=dict(ray_count=g['rays']['paths'],failures=g['rays']['failures'])
        if device is None:
            info.update(stage='incomplete ray set',failed=g.get('failure_witnesses'))
            grids.append(info)
            continue
        geo=g['mechanical']['nominal']
        if not geo['separation_established']:
            info.update(stage='overlap or undefined cap',failed_faces=geo.get('failed_faces'),
                        interfering_pairs=geo.get('interfering_pairs'))
            grids.append(info)
            continue
        grids.append(dict(info,stage='fixed sensor',G=opt['G'],C=opt['C'],
                          outer_field_F_minus_C_um=opt['blue_minus_red_split_um'][-1],
                          fixed_sensor_proxy=opt['fixed_sensor_proxy']))
        costs.append(device[0].sum()/(3125. if task=='rms' else 1200.))
        terms.append(device[1].sum(axis=0))
    ok=len(costs)==2
    return (dict(grids=grids,integrated=ok),cp.stack(costs) if ok else None,
            cp.stack(terms) if ok else None)


def replay(lens,task,slots,materials,indices,bends,old,count):
    """Replay the reference once and then each selected candidate. Rank stays unchanged."""
    wide=WideReplay() if task=='wide' else None
    def evaluate(model,bulk):
        return wide(model,bulk) if wide is not None else _geometric(model,task)
    baseline,ref,ref_data=evaluate(lens,old[:,3:])
    rows=[]
    for i,keys in enumerate(materials[:count]):
        r=lens.rows.copy()
        names=list(lens.names)
        alpha=old[:,3:].copy()
        for col,slot in enumerate(slots):
            names[slot]=keys[col]
            r[slot,3:]=indices[i,col,:3]
            alpha[slot]=indices[i,col,3:]
        r[slots[0],0]=bends[i,0]
        r[slots[-1]+1,0]=bends[i,1]
        candidate=replace(lens,rows=r,names=tuple(names))
        result,scores,extra=evaluate(candidate,alpha)
        result.update(shortlist_index=i)
        if ref is not None and scores is not None:
            result.update(minus_reference=dump(scores-ref),
                          lower_both_diagnostics=dump((scores<ref).all()))
            if wide is None:
                result['five_term_delta_um2']=dump(extra-ref_data)
            else:
                result['contrast']=[_compare(x,y) for x,y in zip(ref_data,extra)]
        rows.append(result)
        pulse()
    return dict(reference=baseline,candidates=rows,requested=count,processed=len(rows),
                grid_order=['256','512'] if wide else ['16x64','32x128'],
                scope='In-memory diagnostics only. No exported file, independent edge search or official eligibility.')
