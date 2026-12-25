from adaptive import *
from verify import pupil,field
def audit(a):
    fs=[field(a,h,pupil(ref)[1],120,73,.31) for h in np.linspace(0,21,15)]
    rms=[r['rms_um'] for r in fs]
    return dict(fields=fs,avg=np.mean(rms),worst=max(rms),area=np.mean([r['area'] for r in fs]))
def check_mode(q,a,template):
    U=complement(a)
    f=Chart(a,'C')
    g=np.array(q['grad'])
    norms=np.linalg.norm(g,axis=1)
    G=g/norms[:,None]
    w=U.T@template
    w/=np.linalg.norm(w)
    b=U.T@np.array(q['direction'])
    delta=np.linalg.norm(b-w*(w@b))
    lower=max(q['fixed'],(q['margin']-delta)/np.sqrt(1-delta**2))
    actual=np.linalg.norm(common(np.column_stack((G[:,:8],G[:,8:]@w))))
    assert lower-1e-9<=actual<=q['margin']+1e-9
    p=common(G[:,:8])
    return f,-p/np.linalg.norm(p),norms,dict(lower=lower,approx=actual,full=q['margin'],fixed=q['fixed'],delta=delta)
def run():
    t=time.perf_counter()
    out=Path('T07')
    out.mkdir(exist_ok=True)
    sets=[]
    for file in sorted(Path('T06').glob('???.json')):
        d=json.load(open(Path('../results/D05')/file.name))
        q=json.load(open(file))
        a=np.array(d['1']['lens'])
        U=complement(a)
        w=U@(U.T@q['direction'])
        w/=np.linalg.norm(w)
        sets.append((file.name,a,np.array(d['origin']),q,np.outer(w,w)))
    rows=[dict(lens=ref.tolist(),loss=score(ref,ref)['loss'])]
    for name,a,origin,q,mat in sets:
        template=np.linalg.eigh(sum(z[-1] for z in sets)-mat)[1][:,-1]
        f,v,norms,r=check_mode(q,a,template)
        r.update(trials=[],accepted=False)
        c=a
        for k in range(12):
            h=.2*2**(-k)
            b=f(h*v)
            z=geometry(b)
            assert abs(z['efl_mm']-efl)<1e-9
            slack=.001-np.abs(b[:,0]-origin[:,0]).max()
            r['trials'].append(dict(step=h,slack=slack,edge=z['min_edge_mm']))
            if slack<0 or z['min_edge_mm']<.02 or z['max_curvature']>.08: continue
            new,_=values(b)
            r['trials'][-1]['values']=new.tolist()
            if np.all(np.array(q['initial'])-new>np.maximum([1e-7,1e-4,1e-4],.1*h*norms*r['fixed'])):
                c=b
                r['accepted']=True
                break
        r.update(old=audit(a),eight=audit(c),nine=audit(np.array(q['lens'])),lens=c.tolist())
        (out/name).write_text(json.dumps(r,allow_nan=False))
        rows.append(dict(lens=c.tolist(),loss=score(c,ref)['loss']))
    (out/'archive.json').write_text(json.dumps(dict(history=rows,pool=[],steps=500)))
    print('elapsed, peak KiB',time.perf_counter()-t,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def summary():
    rs=[json.loads(x.read_text()) for x in sorted(Path('T07').glob('???.json'))]
    print(len(rs),'accepted',sum(r['accepted'] for r in rs))
    for k in ['fixed','approx','lower']:
        print(k,np.quantile([r[k]/r['full'] for r in rs],[0,.5,1]))
    for k,l in [('eight','old'),('nine','old'),('nine','eight')]:
        d=np.array([[r[l][key]-r[k][key] for key in ['avg','worst','area']] for r in rs])
        print(k,'vs',l,'median avg/worst/area gain',np.median(d,0),'counts',(d>0).sum(0),'joint',sum(x>0 and y>0 and z<=.005*r[l]['area'] for (x,y,z),r in zip(d,rs)))
if __name__=='__main__':
    run()
    summary()
