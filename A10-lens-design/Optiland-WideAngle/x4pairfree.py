"""Choose a true two-glass edit with all unassigned spectra relaxed.

Dual lower bounds are used to rank a shortlist. The final shortlist cut
is a search heuristic, not a certificate for the omitted material pairs.
"""
from x4relieve import *

def select(key,slots,dst,floor='.65',regular='.00000075',budget='800',limit='16'):
    assert dst.startswith('x4')and len(slots)==2 and '3'not in slots
    p=np.load('models/'+key+'.npz');cap=float(p['cap'])if 'cap'in p else json.load(open('runs/'+key+'_relax.json'))['cap']
    ref=str(p['ref']);floor=float(floor)
    x=p['x'];job=recover(ref,p['I'],p['lock'],floor,cap)
    job.zero=int(np.argmax(abs(x[:16])))
    s1,s2=[int(c)-1 for c in slots]
    assert not job.lock[s1]and not job.lock[s2] and s1!=s2
    job.lock[[s1,s2]]=True
    tick=time.monotonic();gamma=float(regular)
    H,h,s,J,cols,base=x4price.tangent(job,x,6,7,False)
    rest=np.flatnonzero(~job.lock)
    var=np.r_[np.arange(32),(32+6*rest[:,None]+np.arange(3)).ravel()]
    fixed=np.r_[32+6*s1+np.arange(6),32+6*s2+np.arange(6)]
    U,V=hull(job,True)
    A=np.vstack([J[:,var],U[:,cols[var]]])
    B=np.vstack([J[:,fixed],np.zeros((len(U),12))])
    s=np.r_[s,U@x+V]
    sc=SCALES[cols[var]]
    K=H[np.ix_(var,var)]+np.diag(gamma/(sc**2))
    L=H[np.ix_(var,fixed)]
    R=H[np.ix_(fixed,fixed)]+.0000004*np.eye(12)
    w,mu=primal(K,h[var],s,A)
    b=h[var]-A.T@mu;u=-np.linalg.solve(K,b);D=-np.linalg.solve(K,L)
    C=base-mu@s+.5*b@u
    g=h[fixed]-mu@B+L.T@u;Q=R+L.T@D
    ids=known[(alpha[known].max(1)<.022)&(known!=grey)]
    data=np.column_stack((coords,alpha))
    _,kk=np.unique(np.round(data[ids],10),axis=0,return_index=True);idx=ids[np.sort(kk)]
    dx=data[idx]-np.r_[x[35+s1*3:38+s1*3],alpha[job.I[s1]]]
    dy=data[idx]-np.r_[x[35+s2*3:38+s2*3],alpha[job.I[s2]]]
    f1=dx@g[:6]+.5*np.sum(dx*(dx@Q[:6,:6]),axis=1)
    f2=dy@g[6:]+.5*np.sum(dy*(dy@Q[6:,6:]),axis=1)
    a=np.flatnonzero((mu>1.e-11)|(s<1.e-6))
    den=np.linalg.norm(A[a],axis=1);a=a[den>1.e-10]
    G=A[a]@np.linalg.solve(K,A[a].T)
    low=s[a]+A[a]@u;B0=B[a]+A[a]@D
    print('profile',key,base,C,slots,len(idx),len(a),float(min(s)),flush=True)
    toprecord=[];total=0
    for f in range(0,len(idx),20):
        W=C+f1[f:f+20,None]+f2[None,:]+dx[f:f+20]@Q[:6,6:]@dy.T
        ri,rj=np.where(W<base+.00011)
        if len(ri)==0:continue
        cost=W[ri,rj]
        v=np.column_stack((dx[ri+f],dy[rj]));total+=len(v)
        r=low+v@B0.T;m=np.broadcast_to(mu[a],r.shape).copy()
        for _ in range(4):
            for k in range(len(a)):
                z=np.maximum(-m[:,k],-r[:,k]/G[k,k])
                cost-=z*(r[:,k]+.5*z*G[k,k])
                r+=z[:,None]*G[k];m[:,k]+=z
            take=cost<base+.00011
            if not take.any():break
            cost,r,m,v,ri,rj=cost[take],r[take],m[take],v[take],ri[take],rj[take]
        if not take.any():continue
        for k2 in np.argsort(cost)[:min(int(budget),len(cost))]:
            toprecord.append((float(cost[k2]),int(ri[k2]+f),int(rj[k2])))
    menu=sorted(toprecord);records=[]
    print('sample',slots,len(idx)**2,total,len(menu),'sec',round(time.monotonic()-tick,3),flush=True)
    for prior,i,j in menu[:int(budget)]:
        m=np.r_[dx[i],dy[j]];om=s+B@m
        d,dual=primal(K,h[var]+L@m,om,A)
        if min(om+A@d)<-1.e-6:continue
        dist=max(abs(d/sc))
        if dist>2.:continue
        y=np.zeros(len(h));y[fixed]=m;y[var]=d
        pred=base+y@(h+.5*H@y)
        cost=pred+.5*gamma*np.sum((d/sc)**2)+.0000002*m@m+.000008*max(0,dist-.65)**2
        step=np.zeros_like(x);step[cols[var]]=d
        I=job.I.copy();I[s1]=idx[i];I[s2]=idx[j]
        step[35+3*s1:38+3*s1]=dx[i,:3];step[35+3*s2:38+3*s2]=dy[j,:3]
        records.append((float(cost),float(pred),float(dist),prior,I,step))
    assert records
    chosen=[];tally={}
    for row in sorted(records,key=lambda z:z[0]):
        g1,g2=map(int,row[4][[s1,s2]])
        if tally.get(g1,0)>=4 or tally.get(g2,0)>=5:continue
        if any(np.linalg.norm(coords[row[4]]-coords[y[4]])<.006 for y in chosen):continue
        tally[g1]=tally.get(g1,0)+1;tally[g2]=tally.get(g2,0)+1
        chosen.append(row)
        if len(chosen)>=int(limit):break
    head=[dict(index=i,cost=z[0],predicted=z[1],distance=z[2],bound=z[3],pair=[names[z[4][k]]for k in (s1,s2)])for i,z in enumerate(chosen)]
    doc=dict(source=key,score=base,positions=slots,acts=len(a),total=len(idx)**2,initial=total,ranked=len(menu),
      tested=min(len(menu),int(budget)),accepted=len(records),floor=floor,gamma=gamma,elapsed=time.monotonic()-tick,chosen=head)
    Path('runs/'+dst+'_pair.json').write_text(json.dumps(doc,indent=1)+'\n')
    np.savez('models/'+dst+'.npz',ref=ref,key=key,base=x,I=np.stack([q[4]for q in chosen]),step=np.stack([q[5]for q in chosen]),
        old=p['I'],slots=np.array([s1,s2]),lock=job.lock,cap=cap,slot=13)
    print('selected',head[:3],flush=True)

def stage(menu,dst,rows,mode='quick',floor='.65'):
    m=np.load('models/'+menu+'.npz')
    assert dst.startswith('x4')
    for k in map(int,rows.split('+')):
        tag=dst+str(k)
        I=m['I'][k];dx=m['step'][k];x=m['base'];old=m['old'];ref=str(m['ref'])
        job=recover(ref,I,m['lock'],float(floor),float(m['cap']))
        job.zero=int(np.argmax(abs(x[:16])));tick=time.monotonic()
        y=x.copy();level=0.;dt=.52;events=[]
        while level<1.-1.e-10 and len(events)<24 and dt>.0007:
            p=min(dt,1.-level);t=level+p
            start=y+p*dx
            for j in m['slots']:
                start[35+3*j:38+3*j]=(1.-t)*x[35+3*j:38+3*j]+t*coords[I[j]]
                job.absorb[:,2*j]=(1.-t)*alpha[old[j]]+t*alpha[I[j]]
            try:
                mark=[]
                with contextlib.redirect_stdout(io.StringIO()):
                    z=solve(job,start,4,5,10,0,True,lm=1.e-5,marker=mark,limit=.38)
                ok=mark[-1]['slack']>-.00015 and mark[-1]['raw']<.0034
            except (ValueError,AssertionError,ArithmeticError)as e:
                mark=[str(e)[:64]];ok=False
            events.append(dict(t=t,ok=ok,detail=mark[-1]))
            if ok:y=z;level=t;dt=min(1.-level,dt*1.6)
            else:dt*=.5
        data=dict(menu=menu,index=k,fraction=level,events=events)
        if level>1.-1.e-10:
            trace=[]
            if mode!='light':
                with contextlib.redirect_stdout(io.StringIO()):
                    y=solve(job,y,5,6,22,256,True,lm=2.e-6,marker=trace,limit=.4)
            y=job.physical_coordinates(y);r,g,M=state(job,y,6,7,256)
            data.update(score=val(r),slack=min(g.v),T=min(job.T.v),trace=trace)
            np.savez('models/'+tag+'.npz',ref=ref,I=I,lock=job.lock,x=y,slot=13,cap=job.cap_limit)
        data.update(elapsed=time.monotonic()-tick)
        Path('runs/'+tag+'_step.json').write_text(json.dumps(data,indent=1)+'\n')
        print(tag,level,data.get('score'),data.get('T'),round(data['elapsed'],3),flush=True)
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

