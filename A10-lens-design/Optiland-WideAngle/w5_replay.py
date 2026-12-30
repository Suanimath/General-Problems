"""Implicitly transport a real-material candidate, then polish the shared-stop geometry.
Every attempted trace is counted including rejected predictors. No intermediate
score can be used as a competition result.
"""
from w5_project import *
from s4_exchanges import real
from s4_matched import runstage
def drive_real(M,source,I,tag,steps=8,charge=3,lm=2.e-6):
    M.y0=source.copy();M.path=spec(source,I)-source
    M.path[abs(M.path)<1.e-12]=0.
    y,z,states,tr=route(M,tag,1./steps,charge,lm)
    out=dict(real=bool(states[-1][0]>=1.-1.e-8),fraction=states[-1][0],nominal=z[4],min_g=float(min(z[2])),calls=M.calls,
        trace=M.record,predict=tr,stages=[[float(t),float(f),float(g),k]for t,y1,f,g,k in states])
    return y,out

def op(ref,y,I,tag,schedule,floor=.05,cap=.999954,guard=1.,step=.25):
    X,j=decode(y);Z=export(y,I)
    job,b=real(ref,X,I,guard=guard,floor=floor,cap=cap)
    job.extras=tuple(sorted(set(np.arange(step,30.01,step))-set(job.fields)))
    assert np.allclose(Z,b) and not job.pair
    job.__class__=SharedRows;job.split_cap=True
    traces=[]
    for n,m,N,steps,lm in schedule:
        b,D=runstage(job,b,False,n,m,N,steps,False,lm)
        traces.append(D)
    n,m,N=schedule[-1][:3]
    r,g,_=state(job,b,n,m,N)
    out=dict(merit=val(r),slack=float(min(g.v)),stages=traces,origin=tag)
    print('final geometry',tag,out['merit'],out['slack'],flush=True)
    return b,out
def diversity(a,k):
    q=[];seen=set();mat=a['I']
    for positions in [[3,4,5,6],[1,3,4,5,6],list(range(8))]:
        newset=set()
        for idx,I in enumerate(mat):
            if idx in seen:continue
            key=tuple(I[positions])
            if key in newset:continue
            newset.add(key);q.append(idx);seen.add(idx)
            if len(q)>=k:return q
    return q
def replay(src,tag,take='10',cap='60',steps='7',charge='2',lm='.0000018',portion='0',fixed='21',reserve='.05',seeds='-'):
    p=dict(np.load('models/'+src+'.npz'));ref=str(p['ref'])
    folder=Path('runs/'+tag+'_parts');folder.mkdir(exist_ok=True)
    s=int(portion);lim=int(take)
    selected=diversity(p,s+lim)[s:] if seeds=='-' else list(map(int,seeds.split(',')))
    note=[];start=time.monotonic();tc=time.process_time();hist=w5_stats.read()
    for ix,i in enumerate(selected):
        key=tag+'p'+str(i);fp=folder/(key+'.json');arr=folder/(key+'.npz')
        if fp.exists():note.append(json.loads(fp.read_bytes()));continue
        t=time.monotonic();cpu=time.process_time();marker=w5_stats.read()
        I=p['I'][i];y=p['x0']
        M=Model(ref,(),(),int(cap),float(reserve),ds=.5,n=4,m=5)
        q,D=drive_real(M,y,I,key,int(steps),int(charge),float(lm))
        D.update(index=int(i),origin=src,glass=[names[i]for i in I],key=key)

        b=np.full(35,np.nan)
        if D['real'] and D['nominal']<.006:
            try:
                b,B=op(ref,q,I,key,[(5,7,0,int(fixed),.000003)],float(reserve),step=.5)
                D['fit']=B
                if B['slack']>-.0005:
                    m=mtf(joint(b,I),256);D['score256']=m['score'][0]
                    D['Tmin']=float(np.min(m['absorption_only_transmission']))
                    D['dense_rays']=12*int(5+np.sum(__import__('optical').pixels(256)[1]))
            except (ValueError,ArithmeticError)as e:D['error']=str(e)
        D['stats']=stat(t,cpu,marker,M)
        D['stats']['calls']+=sum(j['calls']for j in D.get('fit',{}).get('stages',[]))+('fit'in D)
        np.savez(arr,ref=ref,q=q,b=b,I=I,index=i)
        fp.write_text(json.dumps(D,indent=1,allow_nan=False)+'\n')
        note.append(D)
        print('progress',tag,ix,i,D['fraction'],D['nominal'],D.get('score256'),D.get('Tmin'),D['stats']['cpu_s'],flush=True)
    note.sort(key=lambda p:p.get('score256',1.))
    summary=dict(tag=tag,src=src,indices=selected,stats=stat(start,tc,hist,M),rows=[{k:v for k,v in a.items() if k not in ['trace','predict','stages','fit']} for a in note])
    summary['stats']['calls']=sum(v['stats']['calls'] for v in note)
    Path('runs/'+tag+'.json').write_text(json.dumps(summary,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    print(w5_stats.install(),flush=True);globals()[sys.argv[1]](*sys.argv[2:])

