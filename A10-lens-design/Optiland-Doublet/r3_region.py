"""Verify a large region using a directed Taylor model and exact
rational lower quadratic. Finish with a direct Cartesian Hessian enclosure.
"""
from r3_polynomial import *
from r3_cert import FixedF,rational_solve
from r3_exitproof import hi,lo,mag,rat


def bounds(row):
    a=[Q(float(i))for i in row];assert a[0]<=a[1]
    return a


def cover(tag,frame,width,x,pair):
    r=read('runs/'+tag+'.json')
    path=Path('runs/'+tag+'.npz')
    a=np.load(path)
    assert r['threshold']==LIMIT and r['reference']=='r3focus'
    if 'history'in r:
        assert sha256(path.read_bytes()).hexdigest()==r['file_hash']
        v=r['history'][-1]
        assert sha256(a['boxes'].tobytes()).hexdigest()==v['bound_hash'] and v['live']==len(a['boxes'])
    else:
        v=r['log'][-1]
        assert sha256(a['boxes'].tobytes()).hexdigest()==v['bounds'] and v['survive']==len(a['boxes'])
    assert len(a['boxes'])>0 and (a['pairs']==pair).all() and len(np.unique(a['ids']))==1
    L=[list(map(Q,g))for g in frame];assert L[2]==[0,0,1]
    mult=[rational_solve(L,v) for v in np.eye(3)]
    for i,u in enumerate(mult):
        assert all(isinstance(q,Q)for q in u)
        assert all(sum(q*r for q,r in zip(row,u))==int(i==j)for j,row in enumerate(L))
    mt=list(zip(*mult))
    low=[Q(1000)]*3;high=[-Q(1000)]*3
    for row in a['boxes']:
        c,F,y,h,z=map(bounds,row)
        assert h[0]>0 and F[0]>0
        t=[(c[0]-x[2],c[1]-x[2]),(1/h[1]-x[5],1/h[0]-x[5]),
             (max(Q(99),1/F[1])-101,min(Q(101),1/F[0])-101)]
        assert all(a<=b for a,b in t)
        for i,vec in enumerate(mt):
            v=[(a*u,b*u) for (a,b),u in zip(t,vec)]
            low[i]=min(low[i],sum(map(min,v)))
            high[i]=max(high[i],sum(map(max,v)))
    assert all(-w<=a<=b<=w for a,b,w in zip(low,high,width))
    return dict(source=tag,boxes=len(a['boxes']),pair_index=int(a['ids'][0]),extrema=[[lo(a),hi(b)]for a,b in zip(low,high)],
                file_hash=sha256(path.read_bytes()).hexdigest())


def strong(A,mu):
    # Exact leading principal minors of A - mu I.
    B=[[u-(mu if i==j else 0)for j,u in enumerate(v)] for i,v in enumerate(A)]
    a,b,c=B[0];d,e,f=B[1];g,h,i=B[2]
    assert b==d and c==g and f==h
    m=[a,a*e-b*d,a*(e*i-f*h)-b*(d*i-f*g)+c*(d*h-e*g)]
    assert min(m)>0,m
    return list(map(lo,m))


def comparison(d,mu):
    # For each higher order term keep two factors. Off diagonal products
    # are always charged at their absolute worst sign. On the diagonal
    # exploit z_3<=0, the sign of the focal increment.
    A=[[Q(0)for _ in range(3)]for _ in range(3)]
    tail=Q(d['tail']);assert tail>=0 and d['order']>=2
    G=[None]*3
    for g,s in zip(d['exponents'],d['bounds']):
        a,b=bounds(s);v=max(abs(a),abs(b))
        pos=[i for i,k in enumerate(g)for _ in range(k)]
        if not len(pos):continue
        if len(pos)==1:
            G[pos[0]]=v if pos[0]<2 else -b
            continue
        i,j=pos[:2]
        if i!=j:
            A[i][j]-=v/2;A[j][i]-=v/2
        else:
            t=list(g);t[i]-=2
            value=a if not any(t) else -v
            if any(t)and not(t[0]%2 or t[1]%2):value=min(Q(0),-b if t[2]%2 else a)
            A[i][i]+=value
    for i in range(3):A[i][i]-=tail
    minors=strong(A,mu)
    assert G[2]>0
    minimum=Q(1,100000)
    assert mu*minimum>G[0]+G[1]
    return minimum,dict(absolute_shape_gradient=list(map(hi,G[:2])),focal_slope=lo(G[2]),
            comparison=[[lo(q)for q in row]for row in A],mu=lo(mu),minors=minors,
            exclusion_radius=hi(minimum),excess_lower=lo((mu*minimum-G[0]-G[1])*minimum))


def run(polynomial='r3poly6',out='r3region',source='r3forestA',repeat='r3foldA'):
    iv.REAL=np.float64
    d=read('runs/'+polynomial+'.json')
    assert d['src']==sha256(src(d['order'],d['impl']).encode()).hexdigest()
    key=d['key'];assert key=='r3focus'
    info=report(key);assert info['official'] and info['eligible']
    x=exact(info);pair=load(key)[1]
    loc=(x[2],x[5],Q(101))
    frame=np.asarray(d['frame'])
    width=list(map(Q,d['extent']))
    assert min(width)>0 and all(Q(a)<=value<=Q(b)for value,(a,b)in zip(loc,d['location']))
    assert d['norm'][0]>0.
    covers=[cover(name,frame,width,x,pair)for name in (source,repeat)]
    print('covers',covers)
    eps,proof=comparison(d,Q(1,1000)if d['order']>=6 else Q(9,10000))
    # Any global minimiser in the cube must satisfy ||z||_inf < eps.
    # Work in the unscaled, whitened axes for this final step.
    local=np.array([hi(s*eps) for s in width])
    test=Cap3(key)
    assert np.array_equal(test.g,np.array([k['refractive_indices_FdC']for k in info['geometry']['elements']]))
    center=test.get(loc,local,frame)
    m,_,B,g0,g,H=center
    assert np.array_equal(H.l.T,H.l) and np.array_equal(H.h.T,H.h)
    assert g.h[2]<0. and test.detector[3].l>0.
    slope=-Q(g.h[2])
    cross=mag(H[0,1])
    lower=min(Q(H.l[0,0]),Q(H.l[1,1]))-cross
    size2=mag(g0[0])**2+mag(g0[1])**2
    rad=hi(Q(float(np.sqrt(float(size2))/float(lower)))+Q(1,10**14))
    assert lower>0 and size2<(lower*Q(rad))**2 and 0<rad<min(local)
    # All shape points on that circle have outward gradient. Its unique
    # interior stationary point at f=101 is verified optically below.
    b=test.get(loc,(rad,rad,0.),frame)
    shift=test.detector[2]
    alpha=hi(max(abs(rat(shift.l)-x[6]),abs(rat(shift.h)-x[6])))
    Z=np.zeros((8,8))
    for k,r in ((0,2),(1,5)):
        Z[r,r]=hi(Q(rad)*sum(abs(Q(u))for u in frame[k,:2]))
    Z[6,6]=alpha
    geom=FixedF(info,Z,1.).feasibility(0.)
    # Bound the difference from the submitted physical geometry with no
    # cancellation between almost equal interval objective values.
    dz=101-x[7]
    assert 0<dz<min(local)
    # Changing f alone at fixed c and u requires the physical frame.
    for i,w in enumerate(rational_solve(frame.tolist(),[Q(0),Q(0),-dz])):assert abs(w)<=Q(local[i])
    ref=test.get(loc,(0.,0.,hi(dz)))
    G0=ref[3];J=ref[-1]
    opening=test.get((x[2],x[5],x[7]),np.zeros(3))
    b0,c0=test.detector[:2]
    assert c0.l>0.
    refocus=2500*mag(b0+c0*iv.bracket(x[6]))**2/(9*rat(c0.l))
    gain_f=dz*mag(G0[2])+dz**2*mag(J[2,2])/2
    guarantee=-dz*Q(G0.h[2])+dz**2*Q(J.l[2,2])/2
    gain_shape=size2/(2*lower)
    upper=refocus+gain_f+gain_shape
    assert 0<guarantee<upper
    reference=read('runs/'+key+'_cert.json')
    assert reference['candidate_locked']==info['score']<LIMIT
    a,b=bounds(reference['candidate_interval']);assert b<LIMIT
    doc=dict(reference=key,polynomial=polynomial,hash=sha256(Path('runs/'+polynomial+'.json').read_bytes()).hexdigest(),
       material_index=pair.tolist(),threshold=LIMIT,covers=covers,proof=proof,local_extent=local.tolist(),
       local=summary(center),shape_hessian_min=lo(lower),local_focal_slope_min=lo(slope),stationary_radius=rad,
       physical_halfwidths=np.diag(Z).tolist(),optimal_defocus=shift.pair(),feasibility=geom,
       gain_sensor=hi(refocus),gain_focal=hi(gain_f),gain_shape=hi(gain_shape),
       gain_interval=[lo(guarantee),hi(upper)],minimum_interval=[lo(a-upper),hi(b-guarantee)])
    print('inner ball',local,'min slope',float(slope),'mu',float(lower),'radius',rad)
    print('gain',doc['gain_interval'],'score',doc['minimum_interval'])
    Path('runs/'+out+'.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

