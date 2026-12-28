"""Joint search in five disjoint catalogue coordinates.

Only five of the seven non-grey slots are varied per call. The algebraic
sweep is exact on the specified finite surrogate problem. Row selection,
merit prediction, diversity and projection into real geometry remain
heuristic. Final scoring uses a physically realized lens.
"""
from x4spectral import *
from model import excluded
import itertools

def profile_fixed(t,reg,beta,charge):
    H,c,s,J,cols,base=t
    sc=SCALES[cols[:32]]
    if beta<0.:
        Q,D,U,unreg=x4price.profile(t,reg)
        # Q stores a polynomial including the constant 1 direction.
        return Q[0,0],2*Q[0,1:],Q[1:,1:]+Q[1:,1:].T+charge*np.eye(48)
    K=H[:32,:32]+np.diag(reg/sc**2)
    dx,mu=primal(K,c[:32],s,J[:,:32])
    ii=np.flatnonzero(mu>1.e-11)
    T=J[ii];A=T[:,:32]
    norm=np.sum(A*np.linalg.solve(K,A.T).T,axis=1)
    rho=beta/np.maximum(norm,1.e-16)
    g=c+T.T@(rho*s[ii]-mu[ii]);base=base-mu@s+.5*rho@(s[ii]**2)
    W=H+T.T@(T*rho[:,None])
    W[:32,:32]+=np.diag(reg/sc**2)
    K=W[:32,:32];L=W[:32,32:]
    b=-np.linalg.solve(K,g[:32]);D=-np.linalg.solve(K,L)
    Q=W[32:,32:]+L.T@D+charge*np.eye(48)
    return base+.5*b@g[:32],g[32:]+L.T@b,.5*(Q+Q.T)

def prepare(key,dst,order='12768',floor='.60',width='92',style='full'):
    assert dst.startswith('x4')and not Path('models/'+dst+'.npz').exists()
    src,job,x=source(key,float(floor));n=int(width)
    tick=time.monotonic()
    pos=np.array([int(q)-1 for q in order],int)
    assert len(pos)==len(set(pos))==5 and set(pos)==set(np.flatnonzero(~job.lock))
    assert 8<=n<=144 and job.I[2]==grey
    cols=6*pos[:,None]+np.arange(6)
    t=x4price.tangent(job,x,8,10,False)
    print('basis',key,src,t[-1],min(t[2]),job.floor,order,flush=True)
    cases=[(6.e-7,28.,4.e-7),(2.e-7,450.,2.e-7),(2.e-6,2700.,1.e-6),
        (4.e-7,18000.,1.e-7),(1.e-6,-1.,1.e-6),(6.e-6,-1.,4.e-6)]
    if style=='test':cases=cases[:2]
    if style=='tight':cases=[(7.e-8,50.,1.e-7),(9.e-8,900.,2.e-8),(1.2e-7,40000.,1.e-7),
        (3.e-8,-1.,1.e-7)]
    triples=[profile_fixed(t,*case)for case in cases]
    catalog=np.column_stack((coords,alpha))
    ids=np.array([k for k in known if names[k]not in excluded and k!=grey and np.max(alpha[k])<.022])
    _,ix=np.unique(np.round(catalog[ids],10),axis=0,return_index=True);ids=ids[np.sort(ix)]
    fixed=np.column_stack((x[35:59].reshape(8,3),alpha[job.I]))
    vectors=[];options=[];cost=[];selection=[]
    for i,k in enumerate(pos):
        v=catalog[ids]-fixed[k]
        prior=[np.linalg.norm(v[:,:3],axis=1),
            np.linalg.norm(catalog[ids,:3]-coords[job.I[k]],axis=1)]
        for _,g,Q in triples[:min(3,len(triples))]:
            p=cols[i]
            j=np.delete(cols[:,:3],i,axis=0).ravel()
            S=Q[np.ix_(p,j)];U=Q[np.ix_(j,j)]+3.e-6*np.eye(len(j))
            q=Q[np.ix_(p,p)]-S@np.linalg.solve(U,S.T)
            h=g[p]-S@np.linalg.solve(U,g[j])
            merit=v@h+.5*np.sum(v*(v@q),axis=1)
            merit+=1.e-6*np.sum(v[:,:3]**2,axis=1)**2
            prior.append(merit)
        weights=[1.45,2.1,1.6,1.25,1.4]
        rank=np.min([np.argsort(np.argsort(p))*w for p,w in zip(prior,weights)],axis=0)
        rank[ids==job.I[k]]=-1.
        if k==7:
            for name in ('MISC:Rubin-lowiron','MISC:Rubin-clear','NSG:Pilkington-Optiwhite','SCHOTT:LITHOSIL-Q'):
                rank[ids==names.index(name)]=-1.
        top=np.argsort(rank,kind='stable')[:n]
        options.append(ids[top]);vectors.append(v[top])
        selection.append([names[u]for u in ids[top]])
    vectors=np.array(vectors);options=np.array(options)
    assert np.max(np.abs(vectors+fixed[pos,None,:]-catalog[options]))<1.e-10
    scores=[];cross=[];offset=[]
    for u,h,Q in triples:
        small=np.stack([v@h[p]+.5*np.sum(v*(v@Q[np.ix_(p,p)]),axis=1) for p,v in zip(cols,vectors)])
        pairs=np.stack([Q[np.ix_(a,b)] for a,b in itertools.combinations(cols,2)])
        scores.append(small);cross.append(pairs);offset.append(u)
    path=Path('models/'+dst+'.npz')
    np.savez(path,source=src,anchor=key,I=job.I,base=x,order=pos,options=options,
        vectors=vectors,scores=scores,cross=cross,offset=offset,cases=cases,floor=job.floor)
    doc=dict(source=src,anchor=key,positions=order,n=n,total=n**5,floor=job.floor,models=cases,
        optical_score=t[-1],fixed_slots=[int(a+1)for a in np.flatnonzero(job.lock)],candidates=selection,
        seconds=time.monotonic()-tick)
    Path('runs/'+dst+'_five.json').write_text(json.dumps(doc,indent=1)+'\n')
    print('menu',dst,n**5,len(cases),[a[:5]for a in selection],flush=True)

def verify(key):
    z=np.load('models/'+key+'.npz')
    vectors,scores,cross,offset=[z[t]for t in('vectors','scores','cross','offset')]
    n=scores.shape[-1];assert n<=20
    for j in range(len(scores)):
        best=np.zeros([n]*5)+offset[j]
        for p in range(5):
            sh=[1]*5;sh[p]=n
            best+=scores[j,p].reshape(sh)
        for k,(p,q)in enumerate(itertools.combinations(range(5),2)):
            sh=[1]*5;sh[p]=n;sh[q]=n
            best+=(vectors[p]@cross[j,k]@vectors[q].T).reshape(sh)
        r=np.load('runs/'+key+'_m'+str(j)+'.npz')
        assert len(r['value'])==n**3
        v=best.reshape(n**3,-1)
        u=r['choices']
        expected=best[tuple(u.T)]
        e1=max(abs(expected-r['value']))
        e2=max(abs(np.sort(v.min(1))-np.sort(r['value'])))
        assert max(e1,e2)<1.e-11
        print(key,j,n**5,e1,e2,flush=True)

def diagnostic(key):
    z=np.load('models/'+key+'.npz')
    a,s,h,base=[z[t]for t in ('vectors','scores','cross','offset')]
    ref,job,x=source(str(z['anchor']),float(z['floor']))
    t=x4price.tangent(job,x,8,10,False)
    H,c,g,J,cols,raw=t
    ids=6*z['order'][:,None]+np.arange(6)
    items=[]
    for j,case in enumerate(z['cases']):
        fn=Path('runs/'+key+'_m'+str(j)+'.npz')
        if not fn.exists():continue
        out=np.load(fn);v=out['choices'];C=out['value'];n=len(v)
        y=np.zeros((n,48));pred=base[j]+np.zeros(n)
        for p in range(5):
            y[:,ids[p]]=a[p,v[:,p]]
            pred+=s[j,p,v[:,p]]
        for l,(p,q)in enumerate(itertools.combinations(range(5),2)):
            pred+=np.sum((a[p,v[:,p]]@h[j,l])*a[q,v[:,q]],axis=1)
        b,d,Q=profile_fixed(t,*case)
        poly=b+y@d+.5*np.sum(y*(y@Q),axis=1)
        q=dict(index=j,count=n,maximum_entry=float(np.max(abs(s[j]))),gpu_best=float(C[0]),
            cpu_terms_max_error=float(max(abs(pred-C))),cpu_full_max_error=float(max(abs(poly-C))),
            minimum_eigenvalue=float(np.linalg.eigvalsh(Q).min()))
        reg,beta,charge=case
        if beta<0.:
            m,D,U,unreg=x4price.profile(t,reg)
            t1=D[:,0]+y@D[:,1:].T
            w=np.column_stack((t1,y))
            original=raw+w@c+.5*np.sum((w@H)*w,axis=1)+.5*charge*np.sum(y*y,axis=1)+.5*reg*np.sum((t1/SCALES[cols[:32]])**2,axis=1)
            q.update(uncondensed_error=float(max(abs(C-original))),first_direct=float(original[0]),
                first_geometry_motion=float(max(abs(t1[0]/SCALES[cols[:32]]))))
        items.append(q)
        print('comparison',key,q,flush=True)
    Path('runs/'+key+'_five_audit.json').write_text(json.dumps(items,indent=1)+'\n')

def finish(key,dst,depth='260',limit='26',cap='4',actual='no'):
    assert dst.startswith('x4')and not Path('models/'+dst+'.npz').exists()
    p=np.load('models/'+key+'.npz')
    src,job,x=source(str(p['anchor']),float(p['floor']))
    t=x4price.tangent(job,x,8,10,False)
    H,c,s,J,cols,base=t;sc=SCALES[cols[:32]]
    pos=p['order'];cases=p['cases'];options=p['options'];vectors=p['vectors']
    saved={};tick=time.monotonic();models=[]
    for j in range(len(cases)):
        data=Path('runs/'+key+'_m'+str(j)+'.npz')
        if not data.exists():continue
        r=np.load(data);order=r['choices'];vals=r['value']
        assert np.all(np.diff(vals)>-1.e-12)
        models.append(dict(profile=j,searched=options.shape[1]**5,retained=len(vals),best_prediction=float(vals[0])))
        for k,q in enumerate(order[:int(depth)]):
            code=tuple(q)
            if code in saved:continue
            I=job.I.copy();I[pos]=options[np.arange(5),q]
            y=np.zeros((8,6));y[pos]=vectors[np.arange(5),q]
            saved[code]=(I,y.ravel(),j,k,float(vals[k]))
    assert saved
    print('profiles',key,len(saved),models,flush=True)
    ranking=[];loosened=0
    for reg in (.00000028,.00000115):
        K=H[:32,:32]+np.diag(reg/sc**2)
        for I,y,j,k,loss in saved.values():
            om=s+J[:,32:]@y;g=c[:32]+H[:32,32:]@y
            u,mu,diag=primal(K,g,om,J[:,:32],report=True)
            if diag['minimum']< -1.e-6:continue
            z=np.r_[u,y];score=base+z@(c+.5*H@z)
            risk=float(max(abs(u/sc)))
            norm=float(np.linalg.norm(y))
            metric=score+.5*reg*np.sum((u/sc)**2)+1.e-6*(y@y)+.000008*max(0.,risk-.8)**2
            if risk>2.25:continue
            dx=np.zeros(59);dx[cols[:32]]=u
            row=[metric,float(score),risk,float(diag['minimum']),reg,float(min(om[-12:]+J[-12:,:32]@u)+job.floor),norm,loss]
            ranking.append((row,I,dx,j,k))
    ranking.sort(key=lambda f:f[0][0])
    chosen=[];counts={}
    for row,I,dx,j,k in ranking:
        pair=tuple(I[pos[:2]])
        if counts.get(pair,0)>=int(cap):continue
        if any(np.linalg.norm(coords[I]-coords[a[1]])<.012 for a in chosen):continue
        chosen.append((row,I,dx,j,k));counts[pair]=counts.get(pair,0)+1
        if len(chosen)>=int(limit):break
    table=[dict(index=i,info=row,profile=int(j),rank=int(k),glasses=[names[u]for u in I])
           for i,(row,I,dx,j,k)in enumerate(chosen)]
    doc=dict(source=src,key=key,profiles=models,evaluated=len(saved),corrected=len(ranking),floor=job.floor,
        seconds=time.monotonic()-tick,selected=table)
    Path('runs/'+dst+'_menu.json').write_text(json.dumps(doc,indent=1)+'\n')
    if chosen:np.savez('models/'+dst+'.npz',base=x,ref=src,slot=13,axis='corner',I=np.array([r[1]for r in chosen]),
        info=np.array([r[0]for r in chosen]),d=np.array([r[2]for r in chosen]))
    print('selected',dst,len(chosen),table[:2],flush=True)

if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
