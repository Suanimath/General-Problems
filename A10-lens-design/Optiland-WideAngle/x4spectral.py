"""Round a variable-focal spectral relaxation in the coupled material metric."""
from x4focal import *
from x4sparse import primal
import csv

def source(key,floor):
    p=np.load('models/'+key+'.npz')
    ref=str(p['ref'])
    job,x=chart(ref,floor)
    job.lock[:]=p['lock'];job.split_cap=True
    job.cap_limit=json.load(open('runs/'+key+'_relax.json'))['cap']
    z=p['x']
    assert np.array_equal(job.I,p['I']) and len(z)==59 and job.lock[2]
    return ref,job,z

def menu(key,dst,floor='.65',number='16',seed='30123'):
    assert dst.startswith('x4') and not Path('models/'+dst+'.npz').exists()
    timer=time.monotonic();rng=np.random.default_rng(int(seed));floor=float(floor)
    src,job,x=source(key,floor)
    t=x4price.tangent(job,x,6,7,False)
    H,c,s,J,cols,base=t;A=J[:,:32];B=J[:,32:];sc=SCALES[cols[:32]]
    print('chart',key,base,min(s),x[33:35],flush=True)
    fixed=np.column_stack([x[35:59].reshape(8,3),alpha[job.I]])
    full=np.column_stack([coords,alpha])
    eligible=known[(alpha[known].max(1)<.022)&(known!=grey)]
    idx=np.arange(48).reshape(8,6)+1
    opts=[]
    for i in range(8):
        ids=eligible
        if job.lock[i]:ids=np.array([job.I[i]])
        dv=full[ids]-fixed[i]
        order=np.argsort(np.linalg.norm(dv[:,:3],axis=1)+.25*np.max(abs(dv[:,3:]),axis=1))
        # Restrict identical spectral alternatives for menu diversity.
        ids=ids[order]
        _,unique=np.unique(np.round(full[ids],10),axis=0,return_index=True)
        ids=ids[np.sort(unique)][:400]
        opts.append((ids,full[ids]-fixed[i]))
    seeds={};proposals={}
    for gamma,charge,radius in [(2.e-6,2.e-6,.55),(2.e-7,2.e-7,.85),(6.e-6,1.e-5,.42),(1.e-5,5.e-5,.26),
                               (7.e-7,2.e-5,.27),(1.e-7,3.e-6,.62),(3.e-5,2.e-6,.75)]:
        Q,D,U,unreg=x4price.profile(t,gamma)
        W=Q.copy();W[1:,1:]+=charge*np.eye(48)
        # Penalize catalogue motions that produce a large predicted shape step.
        X=D/sc[:,None]
        kexp=U[-12:];logscale=.002
        n=31
        z=np.zeros((n,49));z[:,0]=1.;I=np.empty((n,8),int)
        bag=[]
        for i,(ids,v)in enumerate(opts):
            k=np.flatnonzero(np.linalg.norm(v[:,:3],axis=1)<radius)
            if len(k)<4:k=np.arange(min(4,len(v)))
            v,ids=v[k],ids[k];p=idx[i]
            first=(np.minimum(1.-1.e-6,rng.random(n)**2.5)*min(24,len(v))).astype(int)
            first[0]=0
            I[:,i]=ids[first];z[:,p]=v[first]
            h=np.sum(v*(v@W[np.ix_(p,p)]),axis=1)
            bag.append((p,ids,v,h,kexp[:,p]@v.T))
        def record():
            q=np.sum((z@W)*z,axis=1)
            g=z@U.T
            report=q+np.maximum(0,-g[:,-12:].min(1))*logscale
            report+=5.e-5*np.maximum(0,-g.min(1)-.001)
            report+=1.e-5*np.maximum(0,np.max(abs(z@X.T),axis=1)-.6)**2
            for j in np.argsort(report):
                pair=tuple(I[j])
                if pair not in proposals or report[j]<proposals[pair]:proposals[pair]=float(report[j])
        record()
        for it in range(9):
            initial=I.copy()
            for i in rng.permutation(np.flatnonzero(~job.lock)):
                p,ids,v,h,tf=bag[i];z[:,p]=0.
                score=2.*(z@W[:,p])@v.T+h
                bad=np.maximum(-(z@kexp.T)[:,:,None]-tf,0.)
                score+=np.max(bad,axis=1)*logscale
                if it<3:score+=rng.normal(size=score.shape)*(2.e-6*.4**it)
                select=np.argmin(score,axis=1)
                z[:,p]=v[select];I[:,i]=ids[select]
            record()
            if np.array_equal(I,initial):break
        print('prior',gamma,charge,len(proposals),min(proposals.values()),flush=True)
    best={}
    seq=sorted(proposals,key=proposals.get)[:460]
    for k in seq:
        choice=np.array(k);v=(full[choice]-fixed).ravel()
        for gamma in (1.e-6,6.e-6):
            K=H[:32,:32]+np.diag(gamma/sc**2)
            om=s+B@v
            step,dual=primal(K,c[:32]+H[:32,32:]@v,om,A)
            g=om+A@step
            y=np.r_[step,v]
            score=base+y@(c+.5*H@y);move=max(abs(step/sc));dist=np.linalg.norm(v)
            if min(g)<-1.e-5 or move>1.8:continue
            metric=score+.5*gamma*np.dot(step/sc,step/sc)+.000003*dist**2+.00001*max(0,move-.65)**2
            dx=np.zeros(59);dx[cols[:32]]=step
            row=(metric,score,move,min(g),gamma,min(g[-12:])+floor,dist)
            if k not in best or metric<best[k][0][0]:best[k]=(row,dx)
    assert best
    selected=[];chosen=[]
    for k in sorted(best,key=lambda a:best[a][0][0]):
        if len(chosen)>=int(number):break
        sim=min([np.linalg.norm(full[list(k),:3]-full[list(u),:3])for u in chosen]or[99])
        if sim<.015:continue
        chosen.append(k)
        selected.append(dict(index=len(chosen)-1,info=best[k][0],glasses=[names[i]for i in k]))
    np.savez('models/'+dst+'.npz',base=x,ref=src,slot=13,axis='corner',I=np.asarray(chosen),anchor=key,
       info=np.asarray([best[k][0]for k in chosen]),d=np.stack([best[k][1]for k in chosen]))
    doc=dict(source=src,chart=key,prior_count=len(proposals),corrected_count=len(best),floor=floor,score=base,
        seconds=time.monotonic()-timer,selected=selected)
    Path('runs/'+dst+'_menu.json').write_text(json.dumps(doc,indent=1)+'\n')
    print(dst,len(chosen),selected[:2],flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

