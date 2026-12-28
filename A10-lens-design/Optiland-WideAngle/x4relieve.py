"""Sequential material projection with the remaining real-index hull relaxed.

At each commit, predict the cost of a true material after all geometry and
all uncommitted spectra compensate the edit. Between commits, recompute the
nonlinear constrained optimum. Only fully committed designs may be exported.
"""
from x4focal import *
from x4path import W
from x4sparse import primal

def recover(ref,I,lock,floor,cap):
    job,_=design_point(ref,I=I,fix=lock)
    job.__class__=Zoom;job.split_cap=True;job.floor=floor;job.cap_limit=cap
    job.starts=(23.52001,24.47999,3.800002,4.199998)
    assert job.lock[2] and job.I[2]==grey and cap<=.9997
    return job

def options(job,x,nameslot,keep=70,gamma=2.e-6):
    H,c,s,J,cols,base=x4price.tangent(job,x,5,6,False)
    material=np.column_stack((coords,alpha))
    targets=known[(known!=grey)&(alpha[known].max(1)<.022)]
    free0=np.flatnonzero(~job.lock)
    report=[]
    for slot in nameslot:
        assert slot in free0
        now=np.r_[x[35+3*slot:38+3*slot],alpha[job.I[slot]]]
        delta=material[targets]-now
        order=np.argsort(np.linalg.norm(delta[:,:3],axis=1)+.5*np.max(abs(delta[:,3:]),axis=1))
        ids=targets[order]
        _,ii=np.unique(np.round(material[ids],9),axis=0,return_index=True)
        ids=np.unique(np.r_[ids[np.sort(ii)[:keep]],job.I[slot]])
        job.lock[slot]=True
        R,b=hull(job,True)
        variables=np.r_[np.arange(32),(32+6*free0[free0!=slot][:,None]+np.arange(3)).ravel()]
        i=32+6*slot+np.arange(6)
        coord=cols[variables]
        assert max(coord)<59
        sc=SCALES[coord]
        K=H[np.ix_(variables,variables)]+np.diag(gamma/sc**2)
        A=np.vstack([J[:,variables],R[:,coord]])
        s0=np.r_[s,R@x+b]
        Lin=H[np.ix_(variables,i)]
        J0=J[:,i]
        job.lock[slot]=False
        for k in ids:
            m=material[k]-now;rhs=s0.copy()
            rhs[:len(s)]+=J0@m
            d,mul=primal(K,c[variables]+Lin@m,rhs,A)
            slack=rhs+A@d
            if min(slack)<-1.e-6:continue
            move=max(abs(d/sc))
            v=np.zeros(len(c));v[variables]=d;v[i]=m
            pred=base+v@(c+.5*H@v)
            value=pred+.5*gamma*np.linalg.norm(d/sc)**2+3.e-7*m@m+1.e-5*max(0,move-.55)**2
            dx=np.zeros_like(x);dx[coord]=d
            dx[35+3*slot:38+3*slot]=m[:3]
            row=dict(position=int(slot+1),glass=names[k],score=float(pred),metric=float(value),shift=float(move),
                spectrum_distance=float(np.linalg.norm(m[:3])),min_g=float(min(slack)),predicted_min_T=float(min(slack[len(s)-12:len(s)])+job.floor))
            if move<2.:report.append((row,dx,k))
    return sorted(report,key=lambda u:u[0]['metric'])

def take(ref,old,x,choice,mode='quick'):
    row,dx,k=choice
    pos=row['position']-1
    I=old.I.copy();I[pos]=k;locked=old.lock.copy();locked[pos]=True
    job=recover(ref,I,locked,old.floor,old.cap_limit)
    job.zero=old.zero
    y=x.copy();level=0.;dt=1.;attempts=[];t0=time.monotonic()
    while level<1.-1.e-10 and dt>.0008 and len(attempts)<22:
        coeff=min(dt,1.-level);t=level+coeff
        guess=y+coeff*dx
        guess[35+3*pos:38+3*pos]=(1.-t)*x[35+3*pos:38+3*pos]+t*coords[k]
        job.absorb[:,2*pos]=(1.-t)*alpha[old.I[pos]]+t*alpha[k]
        trace=[]
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                z=solve(job,guess,4,5,13 if t==1. else 7,0,True,lm=4.e-6,marker=trace,limit=.34)
            valid=trace[-1]['raw']<.0037 and trace[-1]['slack']>-.00020
        except(AssertionError,ValueError,ArithmeticError)as exc:
            valid=False;trace=[str(exc)[:120]]
        attempts.append(dict(start=level,target=t,feasible=valid,record=trace[-1]))
        if valid:
            level=t;y=z;dt=min(dt*1.6,1.-t)
        else:dt*=.49
    if level<1.-1.e-9:raise ValueError(('incomplete assignment',row['glass'],level))
    assert np.max(abs(job.absorb[:,2*pos]-alpha[k]))<1.e-12
    trail=[]
    plans={'quick':[(5,6,20,256)],'full':[(6,7,28,256)],'light':[]}
    for n,m,lim,disk in plans[mode]:
        with contextlib.redirect_stdout(io.StringIO()):
            y=solve(job,y,n,m,lim,disk,True,lm=2.e-6,marker=trail,limit=.4)
    y=job.physical_coordinates(y)
    r,g,M=state(job,y,6,7,256)
    if min(g.v)<-3.e-5:raise ValueError(('slack',min(g.v)))
    info=dict(selection=row,steps=attempts,refinement=trail,score=val(r),slack=min(g.v),T=float(min(job.T.v)),
              E=y[33],F=y[34],elapsed=time.monotonic()-t0)
    return job,y,info

def run(key,dst,sequence='7162485',policy='quick',floor='.65',rows='0',width='55',reg='.000002'):
    assert dst.startswith('x4')and not Path('models/'+dst+'.json').exists()
    p=np.load('models/'+key+'.npz')
    ref=str(p['ref']);x=p['x']
    cap=float(p['cap'])if 'cap'in p else json.load(open('runs/'+key+'_relax.json'))['cap']
    job=recover(ref,p['I'],p['lock'],float(floor),cap)
    job.zero=int(np.argmax(abs(x[:16])))
    effective=''.join(u for u in sequence if u!='0' and (u=='9' or not job.lock[int(u)-1]))
    stages=[]
    for it,k in enumerate(effective):
        pos=[int(k)-1]
        if k=='9':pos=np.flatnonzero(~job.lock)
        tic=time.monotonic();choice=options(job,x,pos,int(width),float(reg))
        prices={}
        if k=='9':
            for q,_,_ in choice:prices.setdefault(q['position'],q['metric'])
            hardest=max(prices,key=prices.get)
            choice=[v for v in choice if v[0]['position']==hardest]
            print(dst,'hardest',hardest,prices,flush=True)
        print(dst,'rank',it,len(choice),[r['glass']for r,_,_ in choice[:4]],'first',round(choice[0][0]['metric'],9),flush=True)
        start=int(rows[it])if len(rows)>it else 0
        rejects=[];accepted=False
        for rank in range(start,min(start+3,len(choice))):
            try:
                job,x,rec=take(ref,job,x,choice[rank],policy)
                accepted=True;break
            except(ValueError,ArithmeticError)as exc:
                rejects.append(str(exc)[:158])
        if not accepted:raise ValueError(rejects)
        rec.update(seconds=time.monotonic()-tic,rank=rank,shortlist=[r for r,_,_ in choice[:8]],failed=rejects,projected_best=prices)
        stages.append(rec)
        tag=dst+'k'+str(it+1)
        np.savez('models/'+tag+'.npz',ref=ref,I=job.I,lock=job.lock,x=x,slot=job.slot,cap=cap)
        result=dict(src=key,ref=ref,actual=bool(job.lock.all()),floor=job.floor,cap=cap,assignment=job.lock.tolist(),
           stages=stages,ids=[names[q]for q in job.I],position=rec['selection']['position'])
        Path('runs/'+dst+'_commit.json').write_text(json.dumps(result,indent=1)+'\n')
        print(tag,rec['selection']['glass'],rec['score'],rec['slack'],rec['T'],rec['E'],round(rec['seconds'],2),flush=True)
    if job.lock.all():
        assert np.max(abs(x[35:].reshape(8,3)-coords[job.I]))<1.e-8
        y=merge(np.r_[transfer(x[:33],W,G[job.I]),x[33:35]])
        geom0=mtf(joint(y,job.I),256)
        save(dst,y[:33],job.I,13,*y[33:35],joint=True,contact_after_element=3,gap=job.gap,margin=rec['slack'],
            cap_limit=job.cap_limit,dlimit=job.dlimit,predicted=rec['score'])
        result.update(estimate=geom0['score'][0],T_min=float(np.min(geom0['absorption_only_transmission'])))
        Path('runs/'+dst+'_commit.json').write_text(json.dumps(result,indent=1)+'\n')
        print('actual',dst,result['estimate'],result['T_min'],flush=True)

if __name__=='__main__':
    for arg in sys.argv[1:]:run(*arg.split(','))

