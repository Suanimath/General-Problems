"""Continue the saved GPUQ d5_rearS archive on CPU, without a new
subdivision of the same boxes. Enclose each cluster by one four-dimensional
cube and bound the full score there by a Taylor model and Bernstein form."""
from d5_poly import *
from d5_polar import read,dn,convert,cover,product,hashf
from d5_scale import use_with
import d5_cartesian as c
def digest(x):return hashlib.sha256(x.tobytes()).hexdigest()
def raw(src):
    cfg=read(src)
    m=np.load('runs/'+src+'.npz')
    X=m['boxes'];J=m['labels'];I=m['glass']
    assert digest(X)==cfg['history'][-1]['states'] and digest(J)==cfg['history'][-1]['material']
    assert np.min(X[:,:,1]-X[:,:,0])>=0.
    n=len(cfg['indices'])
    for i,h in enumerate(cfg['history']):
        if h['k']>0:n*=2
        assert h['before']==n==sum(h['flags'].values())
        n=h['flags'].get('0',0)
        assert n==h['after']
    assert n==len(X)
    assert hashlib.sha256(Path('runs/d5_glassdomain.npz').read_bytes()).hexdigest()==cfg['glass_source']
    assert np.array_equal(np.load('runs/d5_glassdomain.npz')['spectrum'][J],I)
    assert cfg['inputs']==read('d5_domain')
    return cfg,X,J,I
def motion(key,coords,index):
    a=report(key)
    c1,c2,_,t,*_=exact(a)
    n=Q(a['geometry']['elements'][0]['refractive_indices_FdC'][1])
    m=Q(G[index,1])
    H=1-(n-1)*t*c1/n
    u=(n-1)*(c2*H-c1)
    r,p,F,v=coords
    B=H/r
    g=(B-H)/u
    d=(u-(m-1)*p)/m
    x=(u+F)/(m-1)-p-d*v
    return [c1,c2,p/B,-x/B],[t,g,B*v/x,Q(0)],x/B
def correct(key,coords,index):
    data=report(key)
    data['geometry']['elements'][1]['refractive_indices_FdC']=G[index].tolist()
    fn=use_with(c.trace,dict(physical=lambda k,x:motion(k,x,index),report=lambda k:data))
    return fn(key,coords)
def cubebox(X):
    a=X[:,:4,0].min(0)
    b=X[:,:4,1].max(0)
    mid=a*.5+b*.5
    ext=np.nextafter(np.maximum(b-mid,mid-a),np.inf)
    for l,r,m,w in zip(a,b,mid,ext):
        assert Q(m)-Q(w)<=Q(l)<=Q(r)<=Q(m)+Q(w)
    return mid,ext
def enclose(cfg,X,j,idx,degree,tag,limit):
    t=time.monotonic()
    center,ext=cubebox(X)
    key=cfg['inputs']['key']
    i=load(key)[1].copy();i[1]=idx
    L=np.ascontiguousarray(G[i])
    h,src,labels=build(degree)
    nodes,_,angles=pupil()
    prefix=fread_as_array(key)
    assert np.array_equal(prefix,cfg['inputs']['shape'])
    geom=np.vstack([prefix[:2],np.zeros((1,2)),prefix[2:]])
    n=len(nodes);args=[geom,L,angles,nodes]
    assert n==1024 and all(v.flags.c_contiguous and v.dtype==float for v in args)
    size=h.begin2(*[v.ctypes.data for v in args],n)
    assert size==n*9
    loc=np.r_[np.repeat(center,2),-.00155,angles[:,0].ravel(),limit]
    frame=np.eye(4);res=np.empty(2*len(labels)+7)
    args=[loc,frame,ext,nodes]
    assert all(v.flags.c_contiguous and v.dtype==float for v in args)
    print('region',j,names[idx],len(X),degree,'center',center,'width',ext,flush=True)
    out=dict(source=src,boxes=digest(X),labels=labels,coordinates=center.tolist(),ext=ext.tolist(),pair=L.tolist(),glass=names[idx],
        key=key,index=int(idx),label=int(j),size=len(X),degree=degree,threshold=limit,loc=loc.tolist(),nodes=digest(nodes),
        certified=False)
    count=h.profile2(*[v.ctypes.data for v in args],n,res.ctypes.data)
    out['time']=time.monotonic()-t
    if not count:
        out['failure']='model unavailable'
        return out
    assert count==len(res)and np.isfinite(res).all()and res[-7]>=0. and res[-6]>0. and res[-2]>0.
    C=res[:-7].reshape(-1,2)
    assert np.all(C[:,0]<=C[:,1])
    score,df,s=correct(key,list(map(Q,center)),idx)
    check=(score-c.ar(limit))*s*s*2048
    assert c.ar(C[0,0])<check<c.ar(C[0,1])
    out.update(coeffs=C.tolist(),remainder=float(res[-7]),stats=res[-6:].tolist(),center_arb=str(score),
        center_check=str(check),time=time.monotonic()-t)
    print('fit',j,str(score),C[0],res[-7],round(out['time'],2),flush=True)
    return out
def certify(row):
    if 'coeffs' not in row:return row
    k=row['degree'];log=[]
    for signs in product([-1,1],repeat=4):
        # On each orthant of the whole unit cube all monomials have
        # fixed sign. Deduct the uniform remainder at the constant.
        tensor=np.zeros((k+1,)*4)
        for p,(a,b)in zip(row['labels'],row['coeffs']):
            sign=math.prod(s**h for s,h in zip(signs,p))
            tensor[tuple(p)]=a if sign>0 else -b
        tensor[(0,)*4]=dn(Q(tensor[(0,)*4])-Q(row['remainder']))
        c,count,depth,bound,axes=cover(convert(tensor),maximum=54,limit=80000)
        log.append(dict(sign=signs,ok=c,boxes=count,depth=depth,bound=bound,axes=axes))
    lower=min(z['bound']for z in log)
    row.update(cells=log,lower=lower,certified=all(z['ok']and z['bound']>0 for z in log))
    if row['certified']:
        row['floor']=dn(Q(row['threshold'])+Q(lower)/(2048*Q(row['stats'][-1])**2))
        assert row['floor']>row['threshold']
    print('cert',row['label'],row['certified'],sum(z['boxes'] for z in log),lower,row.get('floor'),flush=True)
    return row
def run(tag='d5_tail',src='d5_rearS',which='all',degree='6',limit='0.0043005729001'):
    cfg,X,J,I=raw(src)
    pending=np.unique(J).tolist()
    if which!='all':pending=list(map(int,which.split(',')))
    assert set(pending).issubset(set(J))
    assert float(limit)>=.0043005729001 and not Path('runs/'+tag+'.json').exists()
    t=time.monotonic();rows=[]
    for label in pending:
        idx=np.unique(I[J==label]);assert len(idx)==1
        key=cfg['indices'].index(label)
        assert names[idx[0]]==cfg['spectra'][key]
        a=enclose(cfg,X[J==label],label,int(idx[0]),int(degree),tag,float(limit))
        a=certify(a)
        rows.append(a)
        rec=dict(source=src,base=hashf(src),todo=pending,remaining=np.unique(J).tolist(),rows=rows,
             excluded=[v['label']for v in rows if v['certified']],elapsed=time.monotonic()-t)
        tmp=Path('runs/'+tag+'.tmp');tmp.write_text(json.dumps(rec,indent=1)+'\n')
        tmp.replace('runs/'+tag+'.json')
if __name__=='__main__':run(*sys.argv[1:])
