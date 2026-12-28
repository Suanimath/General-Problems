"""Build/validate a GPU sweep of all 35 three-slot exchanges, keeping
the glass table and nominal coordinates identical to x4dualbound.
The lower bounds are only on the local damped model. No global claim.
"""
from x4dualbound import *
from x4focal import chart

def prepare(src,dst,reg='.0000004',charge='.00000025',floor='.60',improvement='.000001',width='1480',curv='none',quartic='0'):
    assert dst.startswith('x4') and not Path('models/'+dst+'.npz').exists()
    job,x=chart(src,float(floor));job.split_cap=True
    assert list(np.flatnonzero(job.I==grey))==[2]
    H,c,s,J,cols,base=x4price.tangent(job,x,8,10,False)
    A,B=J[:,:32],J[:,32:]
    reg,charge=float(reg),float(charge)
    assert min(reg,charge)>0.
    quartic=float(quartic)
    assert quartic>=0.
    if curv!='none':
        from x4geodesic import replace
        H=replace(H,c,s,J,cols,base,curv,reg)
    sc=SCALES[cols[:32]]
    K=H[:32,:32]+np.diag(reg/sc**2)
    L=H[:32,32:]; R=H[32:,32:]+charge*np.eye(48)
    d,mu,diag=primal(K,c[:32],s,A,report=True)
    assert min(mu)>=0. and min(s)>-2.e-6
    b=c[:32]-A.T@mu
    u=-np.linalg.solve(K,b);D=-np.linalg.solve(K,L)
    C=base-mu@s+.5*b@u
    g=c[32:]-B.T@mu+L.T@u
    Q=R+L.T@D;Q=.5*(Q+Q.T)
    assert np.max(abs(d-u))<1.e-7 and (curv!='none' or np.linalg.eigvalsh(Q).min()>0.)
    active=np.flatnonzero((mu>1.e-12)|(s<.0001))
    G=A[active]@np.linalg.solve(K,A[active].T)
    sigma=np.sqrt(G.diagonal())
    assert min(sigma)>1.e-8 and len(sigma)>=12
    G/=np.outer(sigma,sigma)
    side=(s+A@u)[active]/sigma
    op=(B+A@D)[active]/sigma[:,None]
    v=mu[active]*sigma
    catalog=np.column_stack([coords,alpha])
    cand=np.array([k for k in known if names[k]not in excluded and k!=grey and np.max(alpha[k])<.022],int)
    width=int(width)
    assert 2<=width<=len(cand)-1
    positions=[i for i in range(8)if i!=2]
    ids=[];Z=[];W=[]
    for j in positions:
        jj=cand[cand!=job.I[j]]
        M=catalog[jj]-catalog[job.I[j]]
        subset=np.argsort(np.linalg.norm(M[:,:3],axis=1))[:width]
        jj=jj[subset];M=M[subset]
        p=np.arange(6)+j*6
        h=M@g[p]+.5*np.sum(M*(M@Q[np.ix_(p,p)]),axis=1)+quartic*np.sum(M*M,axis=1)**2
        ids.append(jj);Z.append(M);W.append(h)
    pairs=np.array(list(itertools.combinations(range(7),3)))
    q=np.array([np.arange(6)+j*6 for j in positions])
    Q7=Q[np.ix_(q.ravel(),q.ravel())].reshape(7,6,7,6).transpose(0,2,1,3).copy()
    grad=np.array([op[:,p]@M.T for p,M in zip(q,Z)])
    # Greedy row ordering changes only the speed of dual ascent.
    rng=np.random.default_rng(42391)
    z=[];nd=2500
    for i,j,k in pairs:
        a,b,d=rng.choice(width,(3,nd))
        obj=C+np.take(W[i],a)+np.take(W[j],b)+np.take(W[k],d)
        for r,t,l,m in [(i,j,a,b),(i,k,a,d),(j,k,b,d)]:
            obj+=np.sum((Z[r][l]@Q7[r,t])*Z[t][m],axis=1)
        mask=obj<base+1.e-10
        if np.any(mask):
            z.append(side+grad[i][:,a[mask]].T+grad[j][:,b[mask]].T+grad[k][:,d[mask]].T)
    if not z: z=[side+grad[i].T for i in range(7)]
    z=np.vstack(z);order=[]
    for _ in range(len(v)):
        delta=np.maximum(-v,-z)
        gain=-delta*(z+.5*delta)
        score=np.mean(np.log1p(np.maximum(0.,gain*1.e6)),axis=0)
        score[order]=-np.inf
        j=int(score.argmax());order.append(j)
        z+=delta[:,j,None]*G[j]
    side=side[order];v=v[order];G=G[np.ix_(order,order)]
    grad=np.ascontiguousarray(grad[:,order])
    threshold=base-float(improvement)
    np.savez('models/'+dst+'.npz',src=src,I=job.I,x=x,H=H,c=c,s=s,J=J,cols=cols,base=base,
        K=K,L=L,R=R,sc=sc,reg=reg,charge=charge,C=C,Q=Q7,W=np.array(W),Z=np.array(Z),
        side=side,v=v,gram=G,grad=grad,threshold=threshold,ids=np.array(ids),positions=positions,
        pairs=pairs,active=active[order],floor=job.floor,curv=curv,quartic=quartic)
    doc=dict(source=src,score=base,threshold=threshold,reg=reg,charge=charge,floor=job.floor,
       candidate_count=width,combinations=35*width**3,active=active[order].tolist(),initial=diag,curv=curv,quartic=quartic)
    Path('runs/'+dst+'_gpu.json').write_text(json.dumps(doc,indent=1)+'\n')
    print('ready',dst,base,C,threshold,len(v),width,len(pairs),flush=True)

def verify(key,first='0',last='35'):
    model=np.load('models/'+key+'.npz')
    W,Z,Q,C,grad,v,side,G,pairs,threshold=[model[a]for a in('W','Z','Q','C','grad','v','side','gram','pairs','threshold')]
    n=W.shape[1];assert n<=120
    for it,(i,j,k)in enumerate(pairs[int(first):int(last)],start=int(first)):
        raw=np.load('runs/'+key+'_g'+str(it)+'.npz')
        ng=int(raw['limit']);repeat=int(raw['sweeps'])
        c=C+W[i][:,None,None]+W[j][None,:,None]+W[k][None,None,:]
        c+=(Z[i]@Q[i,j]@Z[j].T)[:,:,None]
        c+=(Z[i]@Q[i,k]@Z[k].T)[:,None,:]
        c+=(Z[j]@Q[j,k]@Z[k].T)[None,:,:]
        a,b,d=np.where(c<=threshold)
        scores=c[a,b,d]
        r=side+grad[i][:,a].T+grad[j][:,b].T+grad[k][:,d].T
        z=np.broadcast_to(v,r.shape).copy()
        for _ in range(repeat):
            for l in range(ng):
                h=np.maximum(-z[:,l],-r[:,l])
                z[:,l]+=h
                scores-=h*(r[:,l]+.5*h)
                r+=h[:,None]*G[l]
        pick=(scores<=threshold)
        ids=(n*n*a+n*b+d)[pick]
        assert np.array_equal(np.sort(ids),np.sort(raw['ids'])),(it,len(ids),len(raw['ids']))
        print('verified',it,n**3,len(scores),len(ids),flush=True)

def finish(key,dst,first='0',last='35',limit='14',top='3',budget='0'):
    model=np.load('models/'+key+'.npz')
    assert dst.startswith('x4')and not Path('models/'+dst+'.npz').exists()
    I,x,H,c,s,J,cols,base,K,L,R,sc,reg,charge,W,Z,Q,C,grad,v,side,G,pairs,threshold,ids,positions,floor=[
        model[a]for a in('I','x','H','c','s','J','cols','base','K','L','R','sc','reg','charge','W','Z','Q','C','grad','v','side','gram','pairs','threshold','ids','positions','floor')]
    src=str(model['src']);A,B=J[:,:32],J[:,32:]
    quartic=float(model['quartic'])if 'quartic'in model else 0.
    base,threshold,C,reg,charge,floor=map(float,(base,threshold,C,reg,charge,floor))
    n=W.shape[1];res=[];entries=[];rejected=0;nostatus=0
    for it,(i,j,k)in enumerate(pairs[int(first):int(last)],start=int(first)):
        raw=np.load('runs/'+key+'_g'+str(it)+'.npz')
        slots=''.join(str(positions[q]+1)for q in(i,j,k))
        picks=np.sort(raw['ids'].astype(np.int64))
        nsolve=0;before=len(res);skipped=0
        assert raw['n']==n and list(raw['slots'])==[i,j,k] and raw['threshold']==threshold
        assert np.all(np.diff(picks)>0)
        for start in range(0,len(picks),2048):
            idx=picks[start:start+2048];a,b,d=idx//(n*n),(idx//n)%n,idx%n
            costs=C+W[i,a]+W[j,b]+W[k,d]
            for r,t,u,w in [(i,j,a,b),(i,k,a,d),(j,k,b,d)]:
                costs+=np.sum((Z[r,u]@Q[r,t])*Z[t,w],axis=1)
            delta=side+grad[i][:,a].T+grad[j][:,b].T+grad[k][:,d].T
            m=np.broadcast_to(v,delta.shape).copy()
            for sweep in range(8):
                for l in range(len(v)):
                    h=np.maximum(-m[:,l],-delta[:,l])
                    costs-=h*(delta[:,l]+.5*h)
                    delta+=h[:,None]*G[l]
                    m[:,l]+=h
                mask=costs<=threshold
                a,b,d,costs,m,delta=[u[mask]for u in(a,b,d,costs,m,delta)]
                if not len(costs):break
            if int(budget)>0 and len(costs)>0:
                depth=int(np.ceil(int(budget)*len(idx)/len(picks)))
                if depth<len(costs):
                    order=np.argsort(costs)[:depth]
                    skipped+=len(costs)-depth
                    a,b,d,costs=[z[order]for z in(a,b,d,costs)]
            nsolve+=len(costs)
            for l,pr in enumerate(costs):
                y=np.zeros((8,6));choice=I.copy()
                for q,r in [(i,a[l]),(j,b[l]),(k,d[l])]:
                    y[positions[q]]=Z[q,r];choice[positions[q]]=ids[q,r]
                y=y.ravel()
                om=s+B@y;g=c[:32]+L@y
                w,p,diag=primal(K,g,om,A,report=True)
                move=np.r_[w,y];pred=base+move@(c+.5*H@move)
                extra=quartic*np.sum(np.sum(y.reshape(8,6)**2,axis=1)**2)
                cost=pred+.5*reg*np.sum((w/sc)**2)+.5*charge*(y@y)+extra
                z=g-A.T@p
                dual=base+c[32:]@y+.5*y@R@y-p@om-.5*z@np.linalg.solve(K,z)+extra
                assert min(p)>=0. and cost>=pr-1.e-8 or diag['minimum']< -1.e-7
                if abs(cost-dual)>1.e-8 or diag['minimum']< -1.e-7:
                    nostatus+=int(dual<=threshold)
                    rejected+=1;continue
                if cost>threshold:continue
                dx=np.zeros(59);dx[cols[:32]]=w
                row=[float(cost),float(pred),float(max(abs(w/sc))),float(diag['minimum']),reg,
                      float(min((om+A@w)[-12:])+floor),float(pr),float(cost-dual)]
                res.append((row,choice,dx,slots))
        entries.append(dict(slots=slots,tested=n**3,gpu_survivors=len(picks),re_solved=nsolve,retained=len(res)-before,heuristic_skips=skipped))
        print(dst,slots,len(picks),nsolve,len(res)-before,skipped,flush=True)
    chosen=[];counter={}
    for r in sorted(res,key=lambda q:q[0][0]):
        if len(chosen)>=int(limit):break
        if counter.get(r[3],0)>=int(top):continue
        chosen.append(r);counter[r[3]]=counter.get(r[3],0)+1
    table=[]
    for j,(row,idx,_,slots)in enumerate(chosen):
        table.append(dict(index=j,merit=row[0],estimate=row[1],T=row[5],motion=row[2],
           changed={str(k+1):names[o]for k,o in enumerate(idx)if o!=I[k]}))
    tally={u:sum(r[u]for r in entries)for u in ['tested','gpu_survivors','re_solved','retained','heuristic_skips']}
    info=dict(source=src,prep=key,base=base,threshold=threshold,local_model=True,reg=reg,charge=charge,
      floor=floor,totals=tally,rejected=rejected,unknown=nostatus,entries=entries,choices=table)
    Path('runs/'+dst+'_bound.json').write_text(json.dumps(info,indent=1)+'\n')
    print(dst,tally,nostatus,table[:3],flush=True)
    if chosen:np.savez('models/'+dst+'.npz',base=x,ref=src,slot=13,axis='corner',I=np.stack([z[1]for z in chosen]),
          info=np.array([z[0]for z in chosen]),d=np.stack([z[2]for z in chosen]))
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
