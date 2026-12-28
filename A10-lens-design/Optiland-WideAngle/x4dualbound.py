"""Screen all one/two-glass edits by a nonnegative dual lower bound.

The bound concerns the local quadratic model with linearized constraints.
It does not bound a finite change of the true optical score. In particular
a rejected edit may be useful in a different optical basin or trust model.
"""
from x4sparse import *
from model import excluded
import itertools

def screening(src,dst,reg='.0000007',charge='.0000006',threshold='.65',tol='.000000001',keep='12',group_cap='3',axis='static',triples='0',focus='near'):
    assert dst.startswith('x4') and not Path('models/'+dst+'.npz').exists()
    reg,charge,floor,tol=map(float,(reg,charge,threshold,tol))
    assert min(reg,charge)>0. and tol>=0.
    assert axis in ('static','focal','corner')
    if axis in ('focal','corner'):
        from x4focal import chart
        job,x=chart(src,floor)
        job.split_cap=(axis=='corner')
    else:
        job,x=design_point(src);job.floor=floor
    assert sum(job.I==grey)==1 and job.I[2]==grey
    H,c,s,J,cols,base=x4price.tangent(job,x,8,10,False)
    A,B=J[:,:32],J[:,32:]
    sc=SCALES[cols[:32]]
    K=H[:32,:32]+np.diag(reg/sc**2)
    L=H[:32,32:]
    R=H[32:,32:]+charge*np.eye(48)
    d0,mu,initial=primal(K,c[:32],s,A,report=True)
    assert min(mu)>=0. and min(s)>-2.e-6
    # Minimize the Lagrangian over geometry using a fixed feasible dual.
    b=c[:32]-mu@A
    u=-np.linalg.solve(K,b)
    D=-np.linalg.solve(K,L)
    C=base-mu@s+.5*b@u
    g=c[32:]-mu@B+L.T@u
    Q=R+L.T@D
    Q=.5*(Q+Q.T)
    assert np.max(abs(d0-u))<1.e-7 and np.linalg.eigvalsh(Q).min()>0.
    assert abs(C-base)<1.e-5
    side=s+A@u;op=B+A@D
    active=np.flatnonzero((mu>1.e-12)|(s<.0001))
    while len(active)>95: active=np.unique(np.r_[np.flatnonzero(mu>1.e-12),active[::2]])
    gram=A[active]@np.linalg.solve(K,A[active].T)
    assert min(np.diag(gram))>1.e-14
    catalog=np.column_stack([coords,alpha])
    cand=np.array([k for k in known if names[k]not in excluded and k!=grey and np.max(alpha[k])<.022],int)
    assert all(j in cand for k,j in enumerate(job.I)if k!=2)
    width=int(triples)
    assert 0<=width<=400
    relaxed=None
    if width and focus not in ('near','mixed'):
        relaxed=np.load('models/'+focus+'.npz')['x'][35:59].reshape(8,3)
    Z=[];cost=[];ids=[];offset=[]
    for i in range(8):
        idx=cand[cand!=job.I[i]]
        M=catalog[idx]-catalog[job.I[i]]
        p=np.arange(6)+i*6
        h=M@g[p]+.5*np.sum(M*(M@Q[np.ix_(p,p)]),axis=1)
        if width:
            near=np.linalg.norm(M[:,:3],axis=1)
            if focus=='near':
                order=near
            elif focus=='mixed':
                order=np.minimum(np.argsort(np.argsort(near)),np.argsort(np.argsort(h)))
            else:
                target=np.linalg.norm(coords[idx]-relaxed[i],axis=1)
                order=np.minimum(np.argsort(np.argsort(near))*2,np.argsort(np.argsort(target)))
            q=np.argsort(order)[:width]
            idx,M,h=idx[q],M[q],h[q]
        ids.append(idx);Z.append(M);cost.append(h);offset.append(p)
    tick=time.monotonic();records=[];out=[]
    max_err=0.;min_diff=float('inf');numerical=0
    threshold=base+tol
    groups={k:dict(count=0,min_minus_base=None)for k in ('initial','coordinate','final_dual')}
    def record(k,x):
        if not np.size(x):return
        a=groups[k];a['count']+=int(np.size(x))
        b=float(np.min(x)-base)
        if a['min_minus_base']is None or b<a['min_minus_base']:a['min_minus_base']=b
    def consider(i,j,ii,jj,lb,l=None,kk=None):
        nonlocal max_err,min_diff,numerical
        q=np.zeros((len(lb),48))
        q[:,offset[i]]=Z[i][ii]
        if j is not None:q[:,offset[j]]=Z[j][jj]
        if l is not None:q[:,offset[l]]=Z[l][kk]
        # Nonnegative coordinate ascent gives a tighter lower bound. A
        # prematurely stopped ascent can reduce pruning but stays valid.
        grad=side[active]+q@op[active].T
        v=np.broadcast_to(mu[active],grad.shape).copy()
        for sweep in range(4):
            for k in range(len(active)):
                delta=np.maximum(-v[:,k],-grad[:,k]/gram[k,k])
                lb-=delta*(grad[:,k]+.5*delta*gram[k,k])
                grad+=delta[:,None]*gram[k]
                v[:,k]+=delta
            mask=lb<=threshold
            record('coordinate',lb[~mask])
            if not mask.any():return 0
            lb,grad,v,q,ii=lb[mask],grad[mask],v[mask],q[mask],ii[mask]
            if j is not None:jj=jj[mask]
            if l is not None:kk=kk[mask]
        for k,a in enumerate(q):
            om=s+B@a
            b=c[:32]+L@a
            w,p,diag=primal(K,b,om,A,report=True)
            y=np.r_[w,a]
            exact=base+y@(c+.5*H@y)
            value=exact+.5*reg*np.sum((w/sc)**2)+.5*charge*(a@a)
            # Recompute the lower bound from the final nonnegative dual.
            z=b-A.T@p
            d=base+c[32:]@a+.5*a@R@a-p@om-.5*z@np.linalg.solve(K,z)
            record('final_dual',d)
            gap=value-d
            max_err=max(max_err,abs(gap))
            min_diff=min(min_diff,value-lb[k])
            assert min(p)>=0.
            if diag['minimum']< -1.e-7 or abs(gap)>1.e-8:
                numerical+=1
                continue
            if value>threshold:continue
            assert value>=lb[k]-1.e-8
            idx=job.I.copy();idx[i]=ids[i][ii[k]]
            if j is not None:idx[j]=ids[j][jj[k]]
            if l is not None:idx[l]=ids[l][kk[k]]
            dx=np.zeros(59);dx[cols[:32]]=w
            out.append(([float(value),float(exact),float(max(abs(w/sc))),float(diag['minimum']),reg,
              float(min((om+A@w)[-12:])+floor),float(lb[k]),float(gap)],idx,dx))
        return len(q)
    positions=[k for k in range(8)if k!=2]
    if width:
        pair={(i,j):Z[i]@Q[np.ix_(offset[i],offset[j])]@Z[j].T
              for i,j in itertools.combinations(positions,2)}
        for i,j,l in itertools.combinations(positions,3):
            before=len(out);size=seen=nqp=0
            xy=C+cost[i][:,None]+cost[j][None,:]+pair[i,j]
            yz=cost[l][None,:]+pair[j,l]
            for start in range(0,width,5):
                stop=start+5
                table=xy[start:stop,:,None]+yz[None,:,:]+pair[i,l][start:stop,None,:]
                assert np.all(np.isfinite(table))
                record('initial',table[table>threshold]);size+=table.size
                a,b,o=np.where(table<=threshold)
                seen+=len(a)
                for z in range(0,len(a),1024):
                    ii,jj,kk=a[z:z+1024],b[z:z+1024],o[z:z+1024]
                    nqp+=consider(i,j,ii+start,jj,table[ii,jj,kk],l,kk)
            which=str(i+1)+str(j+1)+str(l+1)
            records.append(dict(slots=which,tested=size,initial_survivors=seen,re_solved=nqp,retained=len(out)-before))
            print(dst,which,size,seen,nqp,len(out)-before,round(time.monotonic()-tick,3),flush=True)
    for i,j in ([]if width else [(i,None)for i in positions]+list(itertools.combinations(positions,2))):
        size=0;seen=0;nqp=0;before=len(out)
        if j is None:
            table=C+cost[i]
            record('initial',table[table>threshold])
            r,=np.where(table<=threshold)
            seen=len(r);size=len(table)
            if seen:nqp=consider(i,j,r,None,table[r])
        else:
            W=Q[np.ix_(offset[i],offset[j])]@Z[j].T
            for start in range(0,len(Z[i]),72):
                stop=start+72
                table=C+cost[i][start:stop,None]+cost[j][None,:]+Z[i][start:stop]@W
                record('initial',table[table>threshold])
                size+=table.size
                ri,rj=np.where(table<=threshold)
                seen+=len(ri)
                for k in range(0,len(ri),512):
                    r=ri[k:k+512];t=rj[k:k+512]
                    nqp+=consider(i,j,r+start,t,table[r,t])
        which=str(i+1)+(str(j+1)if j is not None else '')
        records.append(dict(slots=which,tested=size,initial_survivors=seen,re_solved=nqp,retained=len(out)-before))
        print(dst,which,size,seen,nqp,len(out)-before,round(time.monotonic()-tick,3),flush=True)
    out.sort(key=lambda z:z[0][0])
    chosen=[];counter={}
    for proposal in out:
        if len(chosen)>=int(keep):break
        p=tuple(np.flatnonzero(proposal[1]!=job.I))
        if counter.get(p,0)>=int(group_cap):continue
        counter[p]=counter.get(p,0)+1
        chosen.append(proposal)
    sel=[]
    for i,(row,I,_) in enumerate(chosen):
        changes={str(k+1):names[j]for k,j in enumerate(I)if j!=job.I[k]}
        sel.append(dict(index=i,merit=row[0],estimate=row[1],T=row[5],scaled_motion=row[2],changed=changes))
    tally={k:sum(a[k]for a in records)for k in ['tested','initial_survivors','re_solved','retained']}
    assert sum(row['count']for row in groups.values())==tally['tested']
    assert groups['final_dual']['count']==tally['re_solved']
    result=dict(source=src,damped_model=True,local_only=True,reg=reg,charge=charge,floor=floor,base=base,threshold=threshold,
        dual_base=C,initial=initial,max_abs_primal_dual_gap=max_err,min_model_minus_bound=min_diff if np.isfinite(min_diff)else None,
        eligible_materials=len(cand),coordinate_ascent_rows=len(active),elapsed=time.monotonic()-tick,totals=tally,entries=records,choices=sel,
        numerically_rejected=numerical,group_cap=int(group_cap),max_gap_kept=max((abs(r[0][-1])for r in out),default=None),axis=axis,
        lower_bound_groups=groups,triple_width=width,focus=focus)
    Path('runs/'+dst+'_bound.json').write_text(json.dumps(result,indent=1)+'\n')
    print(dst,tally,'best',sel[:2],flush=True)
    if not out:return
    with open('runs/'+dst+'_bound.csv','w',newline='')as fp:
        w=csv.writer(fp)
        w.writerow(['rank','model','unregularized','magnitude','min_slack','reg','T','dual_lb','duality_gap']+
            ['glass_'+str(i+1)for i in range(8)])
        for i,(row,I,_)in enumerate(out):w.writerow([i,*row,*[names[k]for k in I]])
    np.savez('models/'+dst+'.npz',base=x,ref=src,slot=13,axis=axis,I=np.stack([r[1]for r in chosen]),
          info=np.stack([r[0]for r in chosen]),d=np.stack([r[2]for r in chosen]))
if __name__=='__main__':
    for s in sys.argv[1:]:screening(*s.split(','))

