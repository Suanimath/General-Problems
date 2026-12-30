"""Nested real ray enclosures for the scale--coma inverse. Do not discard
any gap in the cubic enumeration or an unresolved interval calculation.
"""
from d5_sagcert import *
def report(tag):
    d=json.loads(Path('runs/'+tag+'.json').read_text());p=Path('runs/'+tag+'.npz')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==d['archive']
    assert hashlib.sha256(rawsrc().encode()).hexdigest()==d['signature']
    with np.load(p) as f:
        ids,branch,I,F,Y=[f[k]for k in ('ids','branch','pairs','f','info')]
        if 'status'in f:assert np.all(f['status']==0) and not d['lost']
    T,cat,idx=allrows()
    assert np.array_equal(I,cat[ids])and d['anchor']==idx and d['target']==T.tolist()
    assert d['catalog']==digest(cat) and d['glass']==digest(np.ascontiguousarray(G[unique],float))
    return d,T,cat,ids,branch,I,F,Y
def run(tag='d5_sagField',src='d5_sagCert',steps='8x1j,32x1j,a,64x1j,a,128x2j,a,256x2j,1024x2j',maximum='100000'):
    assert tag.startswith('d5_')
    d,T,cat,ids,branch,I,f,y=report(src);dev=os.getenv('DEVICE_RMS')=='gpu'
    code=rawsrc();idx=d['anchor'];lim=d['limit']
    out=dict(src=src,source_digest=d['archive'],steps=steps,hardware='GPU FP64'if dev else 'CPU FP64',
       limit=lim,target=T.tolist(),signature=hashlib.sha256(code.encode()).hexdigest(),anchor=idx,
       catalog=d['catalog'],glass=d['glass'],history=[],start=len(ids))
    folder=Path('runs')/(tag+'_blocks')
    folder.mkdir(exist_ok=True)
    t0=time.monotonic()
    for stage_id,stage in enumerate(steps.split(',')):
        prefix=folder/('level%03d'%stage_id)
        sig=hashlib.sha256(json.dumps([d['archive'],out['signature'],stage,dev,lim]).encode()+ids.tobytes()
                   +branch.tobytes()+f.tobytes()+y.tobytes()+pupil()[2].tobytes()+radii().tobytes()).hexdigest()
        subhash=[]
        if stage=='a':
            assert 2*len(ids)<=int(maximum)
            f=divide(f);ids=np.repeat(ids,2);I=cat[ids];branch=np.repeat(branch,2)
            broad=np.repeat(y[:,:2],2,axis=0)
            q=prefix.with_name(prefix.name+'_axis.npz')
            if q.exists():
                with np.load(q)as w:
                    assert str(w['signature'])==sig
                    flags,y=w['flags'],w['info']
                    assert str(w['digest'])==digest(flags)+digest(y)
            else:
                flags,y=axis(T,I,f,broad,dev,lim,code)
                tmp=q.with_suffix('.tmp.npz')
                np.savez_compressed(tmp,signature=sig,flags=flags,info=y,digest=digest(flags)+digest(y))
                tmp.replace(q)
            vals=y[:,3]
            assert np.all(flags<90) and np.all(y[:,:2]==broad)
        else:
            n,fields=map(int,stage.rstrip('j').split('x'));jet=int(stage.endswith('j'))
            sig=hashlib.sha256(sig.encode()+pairs_of_nodes(n).tobytes()).hexdigest()
            flags=np.empty(len(ids),np.int32);vals=np.empty(len(ids),float)
            count=max(12,min(4096,12000//n))
            for b in range(0,len(ids),count):
                sl=slice(b,b+count)
                q=folder/(prefix.name+'_%07d.npz'%b)
                if q.exists():
                    with np.load(q)as ar:
                        assert str(ar['signature'])==sig and int(ar['start'])==b
                        flags[sl]=ar['flags'];vals[sl]=ar['vals']
                        assert str(ar['check'])==digest(np.column_stack((flags[sl],vals[sl])))
                else:
                    flags[sl],vals[sl]=field(T,I[sl],f[sl],y[sl],n,fields,jet,dev,lim,code)
                    tmp=q.with_suffix('.tmp.npz')
                    np.savez_compressed(tmp,start=b,flags=flags[sl],vals=vals[sl],signature=sig,
                        check=digest(np.column_stack((flags[sl],vals[sl]))))
                    tmp.replace(q)
                subhash.append(hashlib.sha256(q.read_bytes()).hexdigest())
        anchor=(ids==idx)&(f[:,1]>=101.)
        assert np.any((flags==0)&anchor)
        mask=(flags==0)|(flags>=90)
        audit=prefix.with_suffix('.npz')
        tmp=audit.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,signature=sig,flags=flags,lower=vals,ids=ids,f=f,branch=branch)
        tmp.replace(audit)
        report0=dict(step=stage,count=len(flags),subhash=subhash,datahash=hashlib.sha256(audit.read_bytes()).hexdigest(),classes=hist(flags),flag_hash=digest(flags),bounds_hash=digest(vals),
          remain=int(mask.sum()),pairs=len(np.unique(ids[mask])),remain_roots=len(np.unique(np.c_[ids[mask],branch[mask]],axis=0)),
          at101=float(vals[anchor].max()),min_bound=float(vals.min()),elapsed=time.monotonic()-t0)
        if stage!='a':report0['nodes']=digest(pairs_of_nodes(n))
        out['history'].append(report0)
        print(stage,len(ids),hist(flags),report0['remain'],report0['pairs'],report0['at101'],round(report0['elapsed'],1),flush=True)
        ids,branch,I,f,y=[q[mask]for q in (ids,branch,I,f,y)]
        dest=Path('runs/'+tag+'.npz');tmp=dest.with_suffix('.tmp.npz')
        np.savez_compressed(tmp,ids=ids,branch=branch,pairs=I,f=f,info=y)
        tmp.replace(dest)
        out.update(archive=hashlib.sha256(dest.read_bytes()).hexdigest(),ids=digest(ids),branch=digest(branch),
                 span=digest(f),rows=digest(y),retained=len(ids),examples=[pair(i) for i in cat[np.unique(ids)[:8]]])
        Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
