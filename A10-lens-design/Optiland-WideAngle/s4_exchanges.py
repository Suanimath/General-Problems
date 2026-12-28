"""From projected glass pairs to true prescriptions. No registration refit or fictitious material."""
from s4_active import *
from s4_lagrange import setup,geometry,known
from model import save
from s4_matched import runstage,Control
import warnings

def real(src,X,I,ct=.13,guard=None,floor=.30,cap=None):
    cfg=loadspec(src)
    if guard is None:guard=cfg['gap']/.0003
    if cap is None:
        default=.9965 if src.startswith('s4dual') else .99978
        if src in ('x4fern','x4mintSoft'):default=.99970
        cap=cfg.get('cap_limit',default)
    double=cfg.get('contacts')==[3,7]
    if np.any(~np.isin(I,known)):raise ValueError('unknown glass')
    job,_=setup(src,fix=[True]*8,I=I,limits=X[33:35],guard=float(guard),gridstep=.125)
    job.__class__=WithSnell if double else Control
    job.pair=double;job.ca=job.cb=ct;job.floor=float(floor)
    job.cap_limit=float(cap);job.dlimit=.019998
    combine=join2 if double else merge
    y=combine(geometry(job,X))
    job.zero=int(np.argmax(abs(y[:16])))
    return job,y

@lru_cache(None)
def loadspec(key):return json.loads(Path('models/'+key+'.json').read_bytes())
def first(src,pool,tag,keep='48',floor='.30',pair='0'):
    import heapq
    t=time.monotonic();np.seterr(all='ignore')
    data=dict(np.load('models/'+pool+'.npz'))
    x=data['xbase'];I0=data['base'];weights=data['pred'];k=int(keep)
    assert np.array_equal(read(src)[1],I0)
    slots={}
    for j,I in enumerate(data['I']):
        s=tuple(np.flatnonzero(I!=I0)+1)
        if int(pair)==1 and not any(q in (7,8) for q in s):continue
        if int(pair)==2 and s!=(7,8):continue
        slots.setdefault(s,[]).append(j)
    take=set()
    for key,index in slots.items():
        for reg in (0.,.00009,.003):
            idx=np.array(index)
            w=weights[idx]
            p=w[:,0]+reg*(w[:,5]**2+.03*w[:,6]**2)
            take.update(idx[np.argsort(p)[:max(3,k//len(slots))]])

    order=sorted(take)
    print('catalogue shortlist',tag,len(order),'in',len(slots),'site groups',flush=True)
    keys=[];ini=[];stats=[];tries=0
    for i in order:
        I=data['I'][i]
        p=data['x'][i];best=1.e9;seed=None
        assert np.max(abs(p[35:59]-coords[I].ravel()))<1.e-8
        assert np.max(abs(p[59:]-alpha[I].ravel()))<1.e-8
        for a in (1.,.67,.25,0.):
            job,y=real(src,x+a*(p-x),I,floor=float(floor))
            tries+=1
            try:
                r,g,_=state(job,y,4,5,0)
                if not np.isfinite(g.v).all() or not np.isfinite(r.v).all():continue
            except (ValueError,ArithmeticError,AssertionError,RuntimeError):continue
            val0=val(r);gap=max(-min(g.v),0.)
            merit=val0+1.3*gap+.01*np.linalg.norm(np.minimum(g.v,0.))
            if merit<best:
                seed=y.copy()
                best=merit;entry=[best,val0,gap,a,weights[i,0],weights[i,5],i]
        if seed is not None:
            ini.append(seed);stats.append(entry);keys.append(I)
    assert keys
    R=np.asarray(stats);ix=np.argsort(R[:,0])
    print('real',tag,tries,len(ini),R[ix[0]],round(time.monotonic()-t,3),flush=True)
    np.savez('models/'+tag+'.npz',src=src,pool=pool,Y=np.array(ini)[ix],I=np.array(keys)[ix],
        base=I0,R=R[ix],arm=np.asarray(order),calls=tries,floor=float(floor))
    for j in ix[:5]:print(R[j,:5],[str(k+1)+' '+names[keys[j][k]] for k in np.flatnonzero(keys[j]!=I0)],flush=True)
if __name__=='__main__' and sys.argv[1]=='first':first(*sys.argv[2:])


def shiftkey(J,I):
    return ''.join(str(k+1)for k in np.flatnonzero(I!=J))
def panel(src,tag,budget='50',kind='rear',maxcases='17'):
    p=dict(np.load('models/'+src+'.npz'))
    name=str(p['src']);t0=time.monotonic()
    a=dict(np.load('models/'+str(p['pool'])+'.npz'))
    X=a['xbase'];I=p['base']
    slot=np.array([shiftkey(J,I) for J in p['I']])
    chosen=[]
    groups=['78','68','67','58','57','7','8','47','48'] if kind=='rear' else list(np.unique(slot))
    for group in groups:
        ix=np.flatnonzero(slot==group)
        if len(ix)==0:continue
        w=p['R'][ix,:]
        cost=w[:,1]+9.e-3*w[:,2]
        order=np.argsort(cost)
        j0=ix[order[0]]
        chosen.append(j0)
        if kind=='rear':
            j1=ix[w[:,4].argmin()]
            if j0!=j1:chosen.append(j1)
    if kind!='rear':
        price=p['R'][chosen][:,1]+.008*p['R'][chosen][:,2]
        chosen=[chosen[j]for j in np.argsort(price)]
    chosen=[-1]+chosen[:int(maxcases)-1]
    done=[]
    store=[]
    for ix in chosen:
        J=p['I'][ix] if ix>=0 else I
        job,y0=real(name,X,J,floor=float(p['floor']))
        y=p['Y'][ix] if ix>=0 else y0
        job.zero=int(np.argmax(abs(y[:16])))
        R=val(state(job,y,4,5,0)[0])
        full={}
        for k,(n,m,B,mu) in enumerate([(4,5,int(budget),8.e-6),(5,6,int(budget)//2,3.e-6)]):
            y,trace=runstage(job,y,job.pair,n,m,0,B,False,mu)
            full[str(k)]=trace
        r,g,_=state(job,y,5,6,0)
        label=shiftkey(J,I)
        record=dict(row=int(ix),slots=label,starting=R,final=val(r),slack=float(min(g.v)),trace=full,tmin=float(min(job.T.v)),
             materials=[names[j]for j in J],time=time.monotonic()-t0)

        done.append(record);store.append((y.copy(),J.copy()))
        print(tag,label,ix,R,val(r),record['slack'],round(time.monotonic()-t0,2),flush=True)
        np.savez('models/'+tag+'.npz',src=name,pool=src,
          Y=np.asarray([k[0]for k in store]),I=np.asarray([k[1]for k in store]),
          cost=np.array([d['final']for d in done]),slack=np.array([d['slack']for d in done]))
        Path('runs/'+tag+'_panel.json').write_text(json.dumps(dict(src=src,limit=int(budget),results=done),indent=1)+'\n')

def polish(src,tag,row='auto',floor='.30',ct='.13',guard='auto',cap='auto',target='regular'):
    p=dict(np.load('models/'+src+'.npz'))
    name=str(p['src'])
    eligibility=np.where(p['slack']< -1.e-6,2.+abs(p['slack']),p['cost'])
    j=int(row) if row!='auto' else int(eligibility.argmin())
    y=p['Y'][j].copy();I=p['I'][j]
    job,_=real(name,np.r_[y[:35],np.zeros(48)],I,float(ct),None if guard=='auto'else float(guard),
               float(floor),None if cap=='auto'else float(cap))
    job.zero=int(np.argmax(abs(y[:16])))
    records=[]
    plan=[(5,6,0,82),(6,8,256,60),(8,10,256,55),(10,12,256,26)] if target=='regular' else [(6,8,256,46),(8,10,256,39)]
    for n,m,N,k in plan:
        y,info=runstage(job,y,job.pair,n,m,N,k,False,3.e-6)
        records.append(info)
        print('refitting',tag,j,n,info['final'],info['elapsed'],flush=True)
    r,g,_=state(job,y,n,m,N)
    s=(physical2 if job.pair else joint)(y,I)
    ev=[mtf(s,K)for K in [256,512]]
    a=dict(src=src,row=j,floor=float(floor),stats=records,min_g=float(min(g.v)),nominal=val(r),
       score256=ev[0]['score'][0],score512=ev[1]['score'][0],T_min=float(np.min(ev[0]['absorption_only_transmission'])))

    print('grid scores',tag,a['score256'],a['score512'],a['min_g'],a['T_min'],flush=True)
    Path('runs/'+tag+'_exchange.json').write_text(json.dumps(a,indent=1)+'\n')
    assert not Path('models/'+tag+'.json').exists()
    save(tag,y[:33],I,13,*y[33:35],joint=True,contact_after_element=3,contacts=[3,7] if job.pair else [3],
          gap=job.gap,margin=a['min_g'],predicted=val(r),cap_limit=job.cap_limit)
    np.savez('models/'+tag+'.npz',src=tag,Y=y[None],I=I)
if __name__=='__main__' and sys.argv[1] in ('panel','polish'):
    globals()[sys.argv[1]](*sys.argv[2:])

