"""Coverage, decision and material checks for the unrestricted sensor search."""
from r3_joint_audit import *
import r3_mirror as mirror
from r3_freealts import free_source,lower_model


def audit(input='r3cp1',prefix='r3dual',stride='64',dst='r3unbounded',*extra):
    iv.REAL=np.float64
    start=time.monotonic();P=catalog();n=int(stride)
    doc,V0=loadfile(input)
    gate=chart(doc['origin'],doc['scale'],doc['focus_scale'])
    assert doc['box']==gate.tolist() and doc['pairs']==digest(P.tobytes())
    assert doc['offset']==0 and doc['stride']==1 and np.array_equal(V0['index'],np.arange(len(P)))
    assert doc['scale']==doc['focus_scale']=='1'and doc['origin']=='r3oct4t'
    code=V0['code'];idx=V0['index'];limit=doc['limit']
    assert np.bincount(code+1,minlength=6).tolist()==doc['screen_histogram']
    out=recheck(P,idx,gate,code,V0['area'])
    assert set(np.unique(code))<={-1,0,1,2,3,4}
    keep=np.flatnonzero((code<=0)|(code==3))
    out.update(input=input,initial=doc['file'],index=digest(keep.tobytes()),screen=len(keep),
        reintroduced=int((code==3).sum()),threshold=limit,prefix=prefix,stride=n)
    test=read('runs/r3dualCheck.json');audit0=read('runs/r3dualHost.json')
    assert test['partition']==mirror.check()and test['file']==audit0['input']
    h=test['kernel']
    records=[];ids=[];smallest=[];partial=np.zeros(2,int);summed=0
    full=0;fuzzy=0
    nearest=np.inf
    for offset in range(n):
        key=prefix+'_%03d'%offset
        d,A=loadfile(key)
        assert d['kernel']==h and d['input']==input and d['source']==doc['file']
        assert d['stride']==n and d['offset']==offset and d['limit']==limit
        assert d['physical_indices']==out['index']and d['count']==len(keep)
        sub=A['id']
        assert np.array_equal(sub,keep[offset::n]) and len(sub)==d['size']
        y=A['axis'];z=A['full']
        sel=np.flatnonzero(y[:,0]<=limit);good=z[:,0]<=limit
        assert np.array_equal(sel,A['sel'])and len(sel)==d['screen']
        assert y.shape==(len(sub),8) and z.shape==(len(sel),8)
        for k in (y,z):
            assert np.all(np.isfinite(k)) and np.all(k[:,0]>=0.)
            assert np.all((k[:,7]==0)|(k[:,7]==1))
            assert np.all((k[:,7]>0)|(k[:,0]==0.))
            assert np.all(k[:,3]>=k[:,2])and np.all(k[:,5]>=k[:,4])
            assert np.all(k[:,0]<=k[:,3])
            fuzzy+=int((k[:,7]==0.).sum())
        part=[int((k[:,1]<2.999999).sum())for k in (y,z)]
        assert d['partial']==part
        partial+=part;full+=len(sel)
        assert np.array_equal(A['keep'],sub[sel[good]])and len(A['keep'])==d['remain']
        if (~good).any():
            nearest=min(nearest,float(z[~good,0].min()))
            for j in np.argsort(np.where(good,np.inf,z[:,0]))[:4]:
                if not good[j]:smallest.append([float(z[j,0]),int(sub[sel[j]])])
        for j in np.flatnonzero(good):
            ids.append(dict(id=int(sub[sel[j]]),lower=float(z[j,0]),center=z[j,2:4].tolist(),
                         motion=z[j,4:6].tolist(),error=float(z[j,6]),valid=int(z[j,7])))
        records.append([key,d['file']]);summed+=len(sub)
    assert summed==len(keep) and len(ids)==len(set(x['id']for x in ids)) and doc['reference']in {u['id']for u in ids}
    assert np.array_equal(P[doc['reference']],load('r3focus')[1])
    done=[];todo=[]
    for r in ids:
        idx=r['id']
        if idx==doc['reference']:continue
        route=[]
        for stem in extra:
            f=Path('runs/'+stem+'_'+str(idx)+'.json')
            if not f.exists():continue
            raw=f.read_bytes();d=json.loads(raw)
            assert d['id']==idx and d['pair']==P[idx].tolist()and d['glass']==G[P[idx]].tolist()
            assert d['scale']==d['focus_scale']=='1'and d['origin']==doc['origin']
            assert d['unrestricted_focus'] and d['rays']==9216
            assert d['source']==digest(free_source(d['degree'])[0].encode())
            assert d['frame']==read('runs/'+doc['origin']+'.json')['frame']
            assert d['analysis']==lower_model(d)
            assert d['f0']==101. and np.isfinite(d['tail'])and d['tail']>=0.
            q=d['analysis']['lower']
            route.append(dict(source=f.name,digest=digest(raw),lower=q))
        r['higher_order']=route
        if any(m['lower']>limit for m in route):done.append(idx)
        else:todo.append(idx)
    reference=read('runs/r3sensor3.json')['result']
    assert reference['compared_to_smaller_box_lower']>=1
    out.update(nearest=nearest,near=sorted(smallest)[:16],full=full,partial=partial.tolist(),unresolved_models=fuzzy,
          reference=doc['reference'],before_polynomial=ids,excluded=done,remaining=todo,
          shards=records,kernel=h,complete=not todo,seconds=time.monotonic()-start)
    if not todo:out['upper_remaining_gain']=reference['upper_remaining_gain']
    path=Path('runs/'+dst+'.json')
    path.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print('all',summed,'brought back',out['reintroduced'],'dense',full,'left',len(ids),'partial',partial,'open',len(todo))
    print(todo[:24])


if __name__=='__main__':audit(*sys.argv[1:])

