"""DG06. Actual-material feedback, with duplicate exclusion and restarts."""
from joint import *
from argparse import ArgumentParser

POLICY=[(.0005,'delta',8,1.),(.0002,'mahal',10,1.),(.0001,'abbe',8,2.),
        (.0003,'delta',10,3.),(.00008,'delta',11,1.),(.0004,'abbe',10,3.),
        (.00005,'mahal',11,2.),(.00012,'delta',10,5.)]
def as_vec(v):
    v=v.copy()
    for key in ['z','q','gaps','rms_um','heights']:v[key]=np.array(v[key])
    return v
def true_merit(v,beta):return v['pure']+beta*v['color']
def repeats(z,g,f,free,cylinder,beta,guard,rounds=8,steps=46,k=5,method='joint',anchor='joint',refit=42,
           policy=POLICY,mu=.004):
    t=perf_counter();cpu=process_time();log=[];seen={code(g)}
    current_g=np.asarray(g);x=np.asarray(z)
    v=fit_block(x,f,free,beta,cylinder,refit,guard,k=k,mu=mu)
    if not allowed(v,cylinder):
        return dict(issue='invalid start',initial=v)
    start=v
    chart=None
    for j in range(rounds):
        guard.tick(j,rounds+1)
        i=j%len(policy)
        ridge,mode,width,pool=policy[i]
        t1=process_time();t2=perf_counter()
        reused=chart is not None
        if not reused:chart=LocalChart(v['z'],f,free,k,beta,cylinder)
        idx=prefixes(chart.z,width,mode,pool,1.4,current_g)
        model=chart.model(idx,ridge)
        rows,info=rank(chart,idx,model,seen,k=8,iterations=2 if method!='free' else 0,limit=1,kind=anchor,per_slot=method=='single')
        info.update(cpu=process_time()-t1,wall=perf_counter()-t2,
                    jac_rays=chart.jac*int(not reused),ref=current_g,ridge=ridge,pool=pool,mode=mode,width=width)
        log.append(info)
        if not rows:continue
        row=rows[0];ids=row['ids'];seen.add(code(ids))
        opt=fit_block(row['z'],f,free,beta,cylinder,steps,guard,k=k,mu=mu)
        info.update(choice=row,fit=opt,changes=int(sum(ids!=current_g)))
        accept=allowed(opt,cylinder) and true_merit(opt,beta)<true_merit(v,beta)
        info['accepted']=accept
        if accept:
            v=opt;current_g=ids;chart=None
    return dict(steps=log,fit=v,ids=current_g,initial=start,cpu=process_time()-cpu,seconds=perf_counter()-t)
def finish(state):
    if 'fit' in state:
        v=state['fit']
        if allowed(v,state['cylinder']):
            d=straight(np.array(v['z']),state['ids'],state['f'],state['free'])
            state['full_grid']=d
            print('raw %7.3f poly %5.3f'%(d['F']*1.e6,max(d['poly_um'])),
                   'acc',sum(a.get('accepted',False) for a in state['steps']),
                   'cpu',round(state['cpu'],3),flush=True)
def run():
    root=DATA/'DG06';guard=Guard(root)
    sources=(2,34,48,0,38,50,20,49,6,40,56,30)
    setup=[('joint','joint',.15),('joint','power',.15),('single','joint',.15),('joint','joint',.025)]
    for j,i in enumerate(sources):
        a=read(DATA/f'DG05/trial_{i}.json')
        x=a['full_grid']
        for k,(method,anchor,beta) in enumerate(setup):
            pos=j*len(setup)+k
            p=root/f'trial_{pos}.json'
            if p.exists():continue
            print(pos,i,method,anchor,beta,flush=True)
            t=process_time()
            r=repeats(np.asarray(x['z']),x['ids'],x['f'],x['free'],a['cylinder'],beta,guard,method=method,anchor=anchor)
            r.update(source=i,method=method,anchor=anchor,beta=beta,f=x['f'],free=x['free'],cylinder=a['cylinder'])
            finish(r)
            save(p,r)
            guard.tick(pos+1,len(sources)*len(setup))
    export(root)
if __name__=='__main__':run()
