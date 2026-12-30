"""Real aimed optics on relaxed glass and on exact support during continuation."""
from w5_project import *
from optimize import ph

def rawp(y,I):
    x,_=decode(y);a=ph(merge(x),I,13)
    s=np.zeros((16,8));s[:,0]=a[:16];s[:,1]=a[16:32];s[:,2:5]=1.
    s[::2,2:5]=a[40:64].reshape(8,3);s[::2,5:8]=a[64:88].reshape(8,3)
    assert abs(s[6,0]-s[5,0])<4e-14 and s[5,1]==0.
    return np.delete(s,5,axis=0),5,a[32]
def validate(y,I,N=256):
    S=rawp(y,I)
    metrics=mtf(S,N)
    return {'score':metrics['score'][0],'T':float(np.min(metrics['absorption_only_transmission'])),
        'grid':N,'data':metrics}
def nearest(y,i):
    u=y[35+3*i:38+3*i];d=np.linalg.norm(U[ordinary]-u,axis=1)
    j=np.argmin(d)
    return ordinary[j],d[j]
def lock(start,label,bind='-',plan='short',floor='.05',regular='.0000015'):
    timer=time.monotonic();cpu=time.process_time();meter=w5_stats.read()
    ref,y,I,free=load_branch(start)
    target=y.copy();I=I.copy();restriction=[];move=list(free)
    if bind!='-':
        for pair in bind.split('/'):
            k=int(pair[0])-1;assert k in move
            J,d=nearest(y,k)
            if len(pair)>1:J=names.index(META.get(pair[1:],pair[1:]))
            assert J in known
            I[k]=J;target[35+3*k:38+3*k]=U[J];target[59+3*k:62+3*k]=alpha[J]
            restriction.append(k);move.remove(k)
    at=Path('runs/'+label+'.json')
    if at.exists():
        doc=json.loads(at.read_bytes());assert doc['start']==start and doc['bind']==bind and doc['plan']==plan
        return
    temp=at.with_suffix('.recover')
    def checkpoint(done,h,before):
        doc=dict(start=start,tag=label,bind=bind,plan=plan,done=done,h=h,before=before,y=y.tolist(),
            process=time.process_time()-cpu+pp, wall=time.monotonic()-timer+pw)
        alt=temp.with_suffix('.partial');alt.write_text(json.dumps(doc,allow_nan=False));alt.replace(temp)
    pp=pw=done=0
    if temp.exists():
        hist=json.loads(temp.read_bytes())
        assert (hist['start'],hist['bind'],hist['plan'])==(start,bind,plan)
        pp,pw,done,h,before,y=hist['process'],hist['wall'],hist['done'],hist['h'],hist['before'],np.array(hist['y'])
        print('resume',label,done,pp,pw,flush=True)
    elif bind!='-':
        N=64 if plan!='probe' else 32
        M=Model(ref,restriction,move,N,float(floor),ds=.5,n=4,m=6)
        M.y0=y.copy();M.path=target-y
        step=.25 if max(abs(M.path))>.03 else 1.
        y,p,steps,trail=route(M,label,step,3,float(regular))
        if steps[-1][0]<1.-1.e-8:
            print('incomplete',label,steps[-1][0],flush=True);return
        h=[dict(calls=M.calls,disk=0,n=4,m=6,trace=M.record)]
    else:h=[]
    if not temp.exists():
        before=validate(y,I);checkpoint(0,h,before)
    print('start',label,before['score'],before['T'],flush=True)
    opts={'short':[(6,8,256,35),(8,10,256,19)],'accurate':[(7,9,256,56),(10,12,256,32)],'probe':[(5,6,0,24)],'screen':[(6,7,256,24)],'initial':[(4,6,0,5)]}
    for ni,(n,m,disk,size) in enumerate(opts[plan]):
        if ni<done:continue
        M=Model(ref,restriction,move,size,float(floor),n=n,m=m,disk=disk,ds=.125 if disk else .5)
        stats=M.evaluate(y)
        if stats is None:print('bad',label,flush=True);return
        y,p=M.adjust(y,stats,M.limit,lm=float(regular),cap=.27)
        h.append(dict(calls=M.calls,disk=disk,n=n,m=m,trace=M.record,initial=stats[4],final=p[4],slack=float(min(p[2]))))
        checkpoint(ni+1,h,before)
        print('stage',label,n,m,p[4],min(p[2]),M.calls,flush=True)


    W=validate(y,I)
    if done>=len(opts[plan]):
        M=Model(ref,restriction,move,1,float(floor),n=6,m=8,ds=.125,disk=256);p=M.evaluate(y)
    for i in range(8):
        if i not in move:
            assert max(abs(spec(y,I)[spline(None,(i,))]-y[spline(None,(i,))]))<1.e-8
    med=stat(timer,cpu,meter,M);med['calls']=sum(z['calls']for z in h)
    med.update(previous_process=pp,previous_wall=pw)
    info=dict(start=start,ref=ref,tag=label,bind=bind,plan=plan,move=move,continuous=bool(move),
        score=W['score'],T=W['T'],prior=before,stats=med,history=h,slack=float(min(p[2])),dense=W,
        nearest=[[i+1,names[nearest(y,i)[0]],nearest(y,i)[1]]for i in move])
    np.savez('models/'+label+'.npz',source=ref,x=y,v=decode(y)[0],goal=I,free=np.array(move,int))
    at.write_text(json.dumps(info,indent=1,allow_nan=False)+'\n')
    temp.unlink(missing_ok=True)
    print('finished',label,W['score'],W['T'],info['nearest'],flush=True)
if __name__=='__main__':
    print(w5_stats.install(),flush=True)
    for spec0 in sys.argv[1:]:lock(*spec0.split(','))


