"""J16. Further accepted joint moves after a real-material optical fit."""
from polish import *
from bending import Bend,layout,sign_id

def gs(g):return tuple(model().index[model().id(g)].ravel())
def actual(z,g):
    require(np.max(abs(triples(z)-model().index[model().id(g)]))<1.e-12,'catalog identity')
def legal(s):
    return 'z' in s and s['min_forward']>0. and min(s['gaps'])>.05 and inside(s['q'],1.e-9)

def aligned(z,g):
    """Isotransfer repair when reduced-thickness transport is out of bounds.
    Projection onto the nearest point in u within the same signs is only a
    warm start. If no same-sign regular branch exists, retain the clipped state."""
    y=new_state(z,model().index[model().id(g)])
    for j in range(2):
        target=layout(z,j)[0]
        if np.max(abs(layout(y,j)[0]-target))<1.e-10:continue
        try:b=Bend(y,j,target)
        except ArithmeticError:continue
        if not b.regular_only:continue
        w=sign_id(z[b.slice])
        ok=[a for a in b.intervals() if a.signs==w]
        if not ok:continue
        vals=[np.clip(b.anchor,a.low,a.high) for a in ok]
        # Also try a one-step fit of the four curvatures at the projected coordinate.
        q=y[b.slice]
        for a,u in zip(ok,vals.copy()):
            du=b.map[:,2]-b.map[:,0]/(u*u)
            v=u-du@(b.curved(u)-q)/(du@du)
            vals.append(np.clip(v,a.low,a.high))
        best=min(vals,key=lambda u:np.linalg.norm(q-b.curved(u)))
        if np.max(abs(b.curved(best)-q))<1.5:y=b.at(best)
    return y

def probe_step(z,spec,beta,mode,idx,seen,settings=(3,8,9,True),cache=None,anchor='aligned',width=11):
    # (penalty scale, box sensitivity, spread)
    params=[(.009,.03,3.),(.003,0.,4.),(.012,.1,2.),(.004,.01,7.),(.002,.025,1.5),(.02,.04,6.)]
    ridge,trust_scale,pool=params[idx%len(params)]
    rows,meta=search(z,spec,beta=beta,mode=mode,settings=settings,cache=cache,
        width=width,ridge=ridge,best=10,trust=trust_scale,pool=pool)
    record=dict(search=meta,idx=idx,ridge=ridge,scale=trust_scale,pool=pool)
    row=next((a for a in rows if gs(a['glasses']) not in seen),None)
    if row is None:return None,record
    g=row['glasses']
    record.update(rank=row['rank'],glasses=g,pred=row['pred'],unbound=row['profiled'])
    start=row['anchor'] if anchor=='raw' else row['warm'] if anchor=='warm' else aligned(z,g)
    actual(start,g)
    return start,record
def repeat(x,spec=BASE_SPEC,beta=1.,mode='anchored',guard=None,rounds=6,steps=42,anchor='aligned'):
    current=x['fit'].copy();g=x['glasses']
    z=np.asarray(current['z'])
    seen={gs(g)}
    info=[];cache=None
    for i in range(rounds):
        if guard is not None:guard.tick(0,1)
        reused=cache is not None
        if cache is None:cache=color_rule(tuple(spec)).evaluate(z,True,beta)
        y,t=probe_step(z,spec,beta,mode,i,seen,cache=cache,anchor=anchor)
        t['new_jac']=not reused
        info.append(t)
        if y is None:continue
        cand=t['glasses']
        seen.add(gs(cand))
        s=trust(y,spec,beta=beta,guard=guard,maxcall=steps)
        t.update(start=y,fit=s)
        if legal(s) and s['merit']<current['merit']:
            current=s;g=cand;z=s['z']
            cache=None
            t.update(accepted=True)
        else:t.update(accepted=False)
    return dict(fit=current,glasses=g,steps=info)
def run():
    root=DATA/'J16';guard=Guard(root)
    inputs=['4_correct_anchored','6_correct_abbe','4_correct_near','6_correct_anchored']
    actions=[('anchored','aligned'),('linear','aligned'),('cubic','aligned'),('anchored','raw'),('anchored','warm')]
    for i,key in enumerate(inputs):
        x=read(DATA/f'J15/{key}.json')
        for mode,anchor in actions:
            f=root/f'{i}_{mode}_{anchor}.json'
            if f.exists():continue
            cpu=process_time();t=perf_counter()
            y=repeat(x,mode=mode,guard=guard,anchor=anchor)
            save(f,dict(**y,key=key,seconds=perf_counter()-t,cpu=process_time()-cpu))
            brief(f'{i} {mode} {anchor}',y['fit'])
            guard.tick(i,len(inputs))
        guard.tick(i+1,len(inputs))
if __name__=='__main__':run()

