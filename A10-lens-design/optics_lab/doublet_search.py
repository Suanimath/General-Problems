"""Matched doublet glass arms, identical d-line transfer and geometry budgets."""
from contextlib import chdir
import d6gpu as d
from .cli import DIR
from .optics import cp,pulse,dump,require
from .proposal import proposals
from .spot_recheck import crosscheck

D=DIR['doublet']
ARMS=['dispersion_distance','real_ray_projection']


def _starts(pairs,cat,x,reference):
    # Shape: [anchor, stratum, arm, slab]. A constant first-column d power
    # at each face plus fixed reduced lengths preserves the entire d ABCD.
    shape=pairs.shape[:-1]
    X=cp.broadcast_to(x[:,None,None,:],shape+(9,)).copy()
    material=cat[pairs]
    old=reference[:,None,None,:,1]
    new=material[...,1]
    ratio=(old-1.)/(new-1.)
    X[...,:2]*=ratio[...,0,None]
    X[...,2]*=ratio[...,1]
    X[...,3]*=new[...,0]/old[...,0]
    X[...,5]*=new[...,1]/old[...,1]
    X[...,8]=.99999998
    X=cp.ascontiguousarray(X.reshape(-1,9))
    I=cp.ascontiguousarray(pairs.reshape(-1,2))
    g=cp.ascontiguousarray(material.reshape(-1,6))
    return X,g,I


def _stage(X,g,slot,config,per,keep):
    # Treat both failed traces and infeasible designs as charged trials.
    history=[]
    raw,cost,status=d.optimize(X,g,slot,*config)
    traceable=(status>0)&cp.isfinite(cost)&cp.isfinite(raw[:,:16]).all(1)
    feasible=traceable&(raw[:,27]>=0.)
    rank=cp.where(feasible,raw[:,26],cp.where(traceable,1.e6+cost,1.e50))
    scores=rank.reshape(-1,per,2)
    selected=cp.argsort(scores,axis=1)[:,:keep,:]
    which=(cp.arange(len(scores))[:,None,None]*per+selected)*2+cp.arange(2)[None,None,:]
    for a in range(2):
        hit=feasible[a::2]
        history.append(dict(arm=ARMS[a],starts=len(hit),traced=dump(traceable[a::2].sum()),
               feasible=dump(hit.sum()),steps_accepted=dump(raw[a::2,28].sum()),
               min_feasible_proxy=dump(cp.min(raw[a::2,26][hit])) if cp.any(hit).item() else None))
    pulse()
    return which.ravel(),history,raw,traceable


def _finish(raw,which,X,g,I,slot,arms,ref,names,save,src):
    state=cp.ascontiguousarray(raw[which,:16])
    G=cp.ascontiguousarray(g[which])
    S=cp.ascontiguousarray(slot[which])
    report,grids=d.audit(state,G,S,retain=True)
    labels=[[names[k] for k in row] for row in dump(I[which])]
    summary=[]
    valid=(grids[0][:,3]==1.)&(grids[1][:,3]==1.)
    for i,name in enumerate(ARMS):
        ok=valid&(arms==i)
        record=dict(arm=name,count=dump((arms==i).sum()),valid=dump(ok.sum()))
        if cp.any(ok).item():
            j=cp.where(ok,grids[0][:,0],cp.inf).argmin()
            scores=cp.stack([m[j,0] for m in grids])
            record.update(ids=labels[j.item()],slot=dump(S[j]),scores=dump(scores),
                          minus_archive=dump(scores-ref[0]),G_C=dump(grids[0][j,1:3]),
                          winner=dump(j))
            record['check']=crosscheck(src,'doublet',state[j],record['ids'],record['slot'],
                                      scores,ref[0],save,'doublet_check'+str(i))
        summary.append(record)
    save('doublet_audit',dict(rows=report,arms=dump(arms),labels=labels,z=dump(X[which]),
                               state=dump(state),slots=dump(S),summary=summary))
    print('paired D6',summary,flush=True)
    return summary


def experiment(cmd,src,save):
    if cmd not in ('doublet1','doublet2'):raise ValueError(cmd)
    wide=cmd=='doublet2'
    width=22 if wide else 12
    with chdir(D):
        names,cat,_,x,g,ids,slots,_,ref=d.inputs()
        baseline=d.archive_replay(g,slots,ref)
    save('doublet_anchors',baseline)
    pairs=[]
    for anchor in d.ANCHORS:
        rows=proposals(src,'doublet',anchor,names,width,[.005,.05] if wide else [.025],save)
        pairs.append(rows[0][2].transpose(0,2,1,3).reshape(-1,2,2))
    selection=cp.stack(pairs)
    per=selection.shape[1]
    X,g,I=_starts(selection,cat,x,g)
    # Include the legal front spherical aperture as an independent branch.
    slot=cp.repeat(cp.asarray([10,0],cp.int32),len(X))
    X,g,I=(cp.concatenate((u,u),axis=0) for u in (X,g,I))
    configs=[(3,4,12,1.,.025),(5,7,24,6.,.01),(7,10,18,90.,.004)]
    for j,config in enumerate(configs):
        keep=[min(8,per),4,2][j]
        which,stats,raw,traceable=_stage(X,g,slot,config,per,keep)
        save('doublet_stage'+str(j),dict(stats=stats,params=config,slots=dump(slot),
             selected=dump(which),indices=dump(I),z=dump(cp.where(cp.isfinite(X),X,0.)),
             traceable=dump(traceable)))
        print('D6',config,stats,flush=True)
        if j+1<len(configs):
            X,g,I,slot=(cp.ascontiguousarray(v[which]) for v in (X,g,I,slot))
            per=keep
    which=which[traceable[which]]
    if not len(which):raise ValueError('all doublet candidates failed')
    return _finish(raw,which,X,g,I,slot,which%2,ref,names,save,src)
