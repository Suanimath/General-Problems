"""Independent index, material-power, colour determinant and bound checks.
Device ray intervals are checked on samples, not recomputed for every row."""
from r3_charts import *
from r3_tma import affine,diagnostic,coordinates,core


def loadfile(tag):
    p=Path('runs/'+tag+'.npz')
    d=read(p.with_suffix('.json'))
    assert digest(p.read_bytes())==d['file']
    return d,np.load(p)


def recheck(P,idx,box,code,area):
    # Outward-rounded host arithmetic; compare against independently
    # rounded device endpoints as well as their separation from the cut.
    c0,c1,c2,t,g,u,delta,f=[iv.Interval(l,h)for l,h in box]
    sel=(code<=0)|(code==4)
    assert len(area)==sel.sum()
    assert np.all(area[:,0]<=area[:,1]) and np.all(area[:,2]<=area[:,3])
    vals=area[code[sel]==4]
    assert np.all(np.maximum(vals[:,0],-vals[:,1])>np.maximum(vals[:,3],-vals[:,2]))
    at=0;minmargin=np.inf
    for start in range(0,len(idx),32768):
        k=slice(start,start+32768);ids=idx[k];x=code[k]
        R=P[ids];W=G[R]
        n,m=map(iv.box,W[:,:,1].T)
        a=1.-(n-1.)*c0*t/n
        v=(n-1.)*(c0-a*c1)
        rev=V[R[:,0]]>V[R[:,1]]
        assert np.array_equal(rev,ids>=len(P)//2)
        assert np.all((x!=1)|np.where(rev,v.h<=0.,v.l>=0.))
        y=np.where(x!=1)[0]
        if not len(y):continue
        v=v[y];n=n[y];m=m[y];a=a[y];W=W[y];rev=rev[y];x=x[y]
        b=a-g*v
        z=-v-(m-1.)*c2*b
        h=b+u*z/m
        c3=(z+1./f)/(h*(1.-m))
        second=(m-1.)*(c2-c3+(m-1.)*u*c2*c3/m)
        assert np.all((x!=2)|np.where(rev,second.l>=0.,second.h<=0.))
        assert np.all((x!=3)|((h*f+delta).h<60.))
        y=np.flatnonzero((x<=0)|(x==4))
        if not len(y):continue
        W=W[y];x=x[y];c3=c3[y]
        F=[iv.box(t)for t in (1.,W[:,0,0],1.,W[:,1,0],1.)]
        C=[iv.box(t)for t in (1.,W[:,0,2],1.,W[:,1,2],1.)]
        a=b=iv.box(1.);v=z=s=iv.box(0.)
        for j,kappa in enumerate((c0,c1,c2,c3)):
            jf=F[j+1]-F[j];jc=C[j+1]-C[j]
            s=s+(jf-jc)*kappa*a*b
            v=v-jf*kappa*a;z=z-jc*kappa*b
            if j==3:break
            l=(t,g,u)[j]
            s=s+l*(C[j+1]-F[j+1])*v*z/(F[j+1]*C[j+1])
            a=a+l*v/F[j+1];b=b+l*z/C[j+1]
        D=v*z*.1
        q=area[at:at+len(x)];at+=len(x)
        assert np.all(s.l<=q[:,0]) and np.all(s.h>=q[:,1])
        assert np.all(D.l<=q[:,2]) and np.all(D.h>=q[:,3])
        margin=np.maximum(s.l,-s.h)-np.maximum(D.h,-D.l)
        assert np.all(margin[x==4]>0.)
        minmargin=min(minmargin,float(np.min(margin[x==4],initial=np.inf)))
    assert at==len(area)
    return dict(compared=int(len(idx)),axis_determinants=at,minimum_color_margin=minmargin if np.isfinite(minmargin) else None)


def reassemble(y):
    # Independent evaluation of the constant, slope and nonlinearity
    # errors. Verify conservatism against the archived device reduction.
    L,H=y[...,0],y[...,1]
    assert np.isfinite(y).all() and (L<=H).all()
    t=np.sum(np.array(y,dtype=np.longdouble),axis=1)*np.longdouble(2500.)/9
    v=t[:,0,0];g=np.abs(t[:,1:9,:]).max(-1).sum(-1);e=t[:,9,1]
    return np.column_stack((v,g,e,np.maximum(0.,v-g-e)))


def run(tag,bound='',number=8):
    iv.REAL=np.float64
    start=time.monotonic();d,u=loadfile(tag)
    P=catalog();chart0=chart(d['origin'],d['scale'],d['focus_scale'])
    assert d['box']==chart0.tolist() and d['pairs']==digest(P.tobytes())
    idx=u['index'];code=u['code'];limit=d['limit']
    assert np.array_equal(idx,np.arange(d['offset'],len(P),d['stride']))
    assert np.bincount(code+1,minlength=6).tolist()==d['screen_histogram']
    assert d['mode']==1 and d['count']==len(idx)
    info=recheck(P,idx,chart0,code,u['area'])
    print('geometry',info)
    a=u['axis'];b=u['dense'];w=u['min_weight']
    assert np.all(np.isfinite(a)) and np.all(np.isfinite(b))and np.all(b>=a)
    f=(code<=0)&(a<=limit)
    assert f.sum()==d['full']and np.sum(w[f]<2.999999)==d['missing']
    ids=idx[f&(b<=limit)]
    assert np.array_equal(ids,u['ids']) and np.array_equal(P[ids],u['pair'])and len(ids)==d['retained']
    info.update(coordinates=d['box'],start=tag,scale=d['scale'],focus_scale=d['focus_scale'],
        origin=d['origin'],certificate=d['file'],catalog=d['pairs'],threshold=limit,pre_dense=int(f.sum()),
        pre_affine=len(ids),full_domain=len(P)==len(idx),partial_rays=d['missing'])
    if bound:
        q,z=loadfile(bound)
        assert d['file']==q['source']and d['pairs']==q['pairs'] and q['input']==tag
        assert q['limit']==limit and all(q[k]==d[k]for k in ('origin','scale','focus_scale'))
        assert np.array_equal(ids,z['input']) and len(ids)==q['count']
        k=np.flatnonzero(z['axis']<=limit)
        assert np.array_equal(k,z['sel']) and len(k)==q['full']
        x=z['q'];actual=reassemble(z['coeff'])
        assert np.max(abs(x[:,:4]-actual)/(1+abs(actual)),initial=0.)<1.e-11
        assert np.all(x[:,3]<=actual[:,3]+1.e-19)
        J=ids[k];new=J[x[:,3]<=limit]
        assert np.all(x[:,3]>=0.) and np.array_equal(new,z['ids']) and np.array_equal(P[new],z['pair'])
        assert q['retained']==len(new) and np.sum(x[:,4]<2.999999)==q['partial']
        nodes,_,ang=pupil();frame=coordinates(q['origin'],q['scale'],q['focus_scale'])
        t=np.argsort(abs(x[:,3]-limit))[:int(number)]
        tests=[]
        if 'mirrored' in q:
            from r3_mirror import check,folded
            assert q['mirrored']==check() and q['kernel']==read('runs/r3mirrorTest.json')['kernel']
        for j in t:
            sample=affine(frame,G[P[J[j]]],nodes,ang)
            if 'mirrored'in q:sample=folded(sample,frame,G[P[J[j]]],ang)
            e=diagnostic(sample,nodes)
            v=np.array([e['value'],e['gradient'],e['remainder'],max(0.,e['lower'])])
            err=float(np.max(abs(x[j,:4]-v)/(1.+abs(v))))
            assert err<1.e-6
            tests.append(dict(id=int(J[j]),cuda=x[j,:4].tolist(),cpu=v.tolist(),error=err))
        info.update(affine_tag=bound,affine_file=q['file'],affine_full=len(J),affine_partial=q['partial'],
            checks=tests)
        ids=new
    ref=np.flatnonzero(np.all(P==load('r3focus')[1],axis=1))
    assert len(ref)==1 and ref[0]==d['reference']
    if ref[0]in idx:assert ref[0]in ids
    info.update(retained=len(ids),ids=ids.tolist(),ref=int(ref[0]),others=int((ids!=ref[0]).sum()),
                elapsed=time.monotonic()-start)
    print('review',tag,bound,len(ids),info['others'],info['elapsed'])
    Path('runs/'+(bound or tag)+'_review.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

