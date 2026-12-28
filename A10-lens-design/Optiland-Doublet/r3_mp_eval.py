"""Replay GPU proposals and independently measure the selected lenses.
Same scrambled design and glass identities, no optimization on the host."""
import r3_aimcolor as inv
import r3_pivot as pv
import r3_orbit as orbit
from r3_glass import *
from r3_outcome import certify
from base import measure,grid
from hashlib import sha256


def summary(tag):
    P=inv.reference()
    path=Path('runs/'+tag+'.npz')
    d=read(path.with_suffix('.json'))
    assert sha256(path.read_bytes()).hexdigest()==d['file']
    projection='screen_cap' in d
    slot=d.get('stop',10)
    src='\n'.join(Path(f).read_text()for f in ['r3_meritpath.cpp','r3_dispersion.cpp','r3_meritpath.cu'])
    if projection:src=pv.source()+'\n'+Path('r3_pivot.cu').read_text()
    if slot==0:
        src=orbit.core(d['wide'])+'\n'+Path('r3_pivot.cu').read_text()
        check=read('runs/r3curvedGpu.json')
        assert d['normal']==check['source'] and d['dense_kernel']==check['readout']
    assert sha256(src.encode()).hexdigest()==d['source']
    side=d['order'];seed=d['seed']
    if side:P=P[:,::-1].copy()
    assert sha256(P.tobytes()).hexdigest()==d['pairs'] and len(P)*(1<<d['power'])==d['trials']
    x=np.load(path)
    i=x['index'];j=x['number'];k=x['root']if not projection else np.zeros_like(i)
    assert sum(d['histogram'])==d['trials']
    assert len(i)==len(x['cost'])==d.get('screen_cap',d['candidates'])
    if projection:assert d['histogram'][-1]==d['candidates']>=len(i)
    else:assert d['candidates']==sum(t*u for t,u in enumerate(d['histogram'][5:]))
    assert (i>=0).all() and (i<len(P)).all() and (j>=0).all() and (j<1<<d['power']).all()
    assert np.all(np.diff((j.astype(np.int64)*len(P)+i)*3+k)>0)
    sel=x['stage']
    assert np.array_equal(np.argsort(x['cost'],kind='stable')[:d['first']],sel)
    adj=np.where(x['live'],x['merit']+np.maximum(x['v'],0.)**2*1.e4,np.inf)
    assert np.array_equal(np.sort(np.argsort(adj,kind='stable')[:32]),np.sort(x['sel']))
    assert np.array_equal(P[i[sel[x['sel']]]],x['pair'])
    assert np.allclose(x['z'][:,8],.999997,rtol=0.,atol=2.e-9)
    # Check selected rays as well as losses outside the shortlist.
    a=np.unique(np.r_[np.arange(0,len(i),max(1,len(i)//83)),sel[x['sel']]])
    g=G[P[i[a]]]
    b=inv.qmc.Sobol(d=12,seed=seed+side).random_base2(d['power'])
    u=b[j[a]]+np.random.default_rng(17*seed+side).random((len(P),12))[i[a]]
    u-=np.floor(u)
    par=inv.choice(u,side,d['law'],d['rho'])
    s=np.ascontiguousarray(u[:,8:])
    if slot==0:
        par=orbit.choice(u,side,d['law'],d['sign'],d['wide'],d['rho'])
        p,l,y,cnt,_=orbit.host(g,par,s,d['mode'],d['steps'],d['wide'])
        assert np.all(cnt==1) and np.max(abs(l-x['length'][a]))<2.e-7
    elif projection:
        p,l,y,cnt,_=pv.pivot(g,par,s,d['mode'],d['steps'])
        assert np.all(cnt==1) and np.max(abs(l-x['length'][a]))<2.e-7
    else:
        p,_,_=inv.aim(g,par,s,d['mode'])
        roots,_,cnt=inv.generate(g,p)
        assert np.all(cnt>k[a])
        y=roots[np.arange(len(a)),k[a]]
    pe=float(np.max(abs(p-x['param'][a])))
    assert pe<(2.e-7 if projection else 2.e-10),pe
    err=float(np.max(abs(y-x['value'][a])/(1+abs(y))))
    assert err<2.e-7,err
    tests=[]
    for r,gg,q in zip(y,g,p):
        c,t=inv.recover(r,gg)
        *_,F,v,w,z,h,l,hits=inv.forward(c,t,gg,q[0])
        target=q[5:].copy()
        if projection:target[2]=r[9]
        tests.append([abs(F-q[1]),np.max(abs(v[:3]*F/q[0]-q[2:5])),np.max(abs(hits-target))])
    m=np.max(tests,axis=0)
    assert np.isfinite(m).all()
    native=[]
    for z,pp,r,e in zip(x['z'],x['pair'],x['r'],x['viol']):
        w,v,_=measure(z,pp,slot,5,0.)
        if np.isfinite(r+e):native.append([abs(w-r)/(1.+r),abs(v-e)/(1.+abs(v))])
    ne=np.max(native,axis=0)
    assert np.max(ne)<2.e-6 and abs((x['r'][0]/20.)**2-d['best'])<1.e-12
    lens=certify(tag+'_locked',x['z'][0],x['pair'][0],slot)
    assert lens['eligible'] and abs(lens['score']-d['best'])<1.e-8
    # One bundle is a triple of wavelengths crossed with three fields.
    # Count the initial objective for every real returned root separately.
    mat=d['first']*sum((h+1)*9*r*s for h,(r,s),*_ in d['stages'])
    dense=d['first']*2*9*(512+3)
    return dict(tag=tag,mode=d['mode'],law=d['law'],order=side,device=d['device'],file=d['file'],
        slot=slot,initial_sign=d.get('sign',0),wide=d.get('wide',0),first_curvature=float(.01*x['z'][0,0]),
        directions=d['trials'],roots=d['candidates'],scored=len(i),finite=d['finite'],selected=len(sel),eligible=d['eligible'],
        unique_glass_shortlist=len(np.unique(i[sel])),audited_roots=len(a),direction_error=pe,root_error=err,
        first_ray_abs=m.tolist(),gpu_host_relative=ne.tolist(),cpu_compared=len(native),winner=lens,
        root_screen_slots=len(i)*81,iterative_slots=mat,refocus_slots=dense,polish=d['polish'],
        seconds=[d[k]for k in ('generate_s','rank_s','opt_s')])


def run(tag,method='01',laws='012',side='01',signs=''):
    rows=[]
    for order in side:
        for law in laws:
            for comb in [s+m for s in signs or ['']for m in method]:
                name=tag+'_'+order+law+comb
                d=summary(name);rows.append(d)
                print(name,d['winner']['score'],d['winner']['independent'],d['first_ray_abs'],d['winner']['glass'])
    assert len({(v['device'],v['directions'],v['iterative_slots'],v['refocus_slots'],str(v['polish'])) for v in rows})==1
    Path('runs/'+tag+'_audit.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

