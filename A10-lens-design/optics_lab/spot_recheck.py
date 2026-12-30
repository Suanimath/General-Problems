"""Rebuild R6/D6 winners and replay using the experimental independent kernels."""
from .optics import cp,dump,require,Lens,FIELDS
from .spot import spot
from .paraxial import LocalABCD
from .cli import catalog


def crosscheck(src,task,state,glasses,stop,metrics,archive,save,label):
    names=[key for g in glasses for key in (g,None)]
    n=len(names)
    tab=catalog(src,task)
    idx=cp.asarray([tab[key] if key is not None else [1.,1.,1.] for key in names],
                   cp.float64)
    if task=='rms':
        require(cp.abs(idx[::2].reshape(-1)-state[24:42])<1.e-12,'rms spectrum mismatch')
        declared=state[42:54].copy()
        radius=state[54]
        c=state[:12]
        t=state[12:24]
    elif task=='doublet':
        if stop not in (0,10):raise ValueError('unsupported stop')
        c=state[:4]
        t=state[4:8]
        radius=state[8]
        if stop==10:
            c=cp.concatenate((cp.zeros(1),c))
            t=cp.concatenate((cp.zeros(1),t))
            idx=cp.concatenate((cp.ones((1,3)),idx))
            names=[None]+names
            stop=0
        declared=cp.full(len(names),-1.,cp.float64)
        declared[stop]=radius
    else:raise ValueError(task)
    clear=declared.copy()
    clear[stop]=radius
    rows=cp.ascontiguousarray(cp.column_stack((c,t,clear,idx)))
    L=Lens(rows,tuple(names),stop,declared,radius,cp.asarray(FIELDS[task],cp.float64))
    plan=LocalABCD(rows)
    report=spot(L,plan,task)
    out=dict(glass=glasses,layout=L.metadata(),first_order=plan.summary(),metrics=report,
             source_grid_scores=dump(metrics),rows=dump(rows),official=False)
    item=dict(independent_integration=report['both_integrated'],consistent=False,beats_archive=False)
    if report['both_integrated']:
        v=cp.asarray([report[key]['fixed_sensor']['fixed_sensor_proxy']
                      for key in ('grid16x64','grid32x128')],cp.float64)
        diff=v-metrics
        agree=cp.all(cp.abs(diff)<2.e-11)
        item.update(consistent=dump(agree),scores=dump(v),solver_difference=dump(diff),
                    versus_archive=dump(v-archive),percent_above_archive=dump((v/archive-1.)*100.),
                    beats_archive=dump(agree&(v<archive-1.e-13).all()&(metrics<archive-1.e-13).all()))
    out.update(comparison=item)
    save(label,out)
    return item
