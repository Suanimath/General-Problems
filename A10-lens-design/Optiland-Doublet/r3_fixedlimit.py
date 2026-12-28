"""Tighten the fixed-front result without subtracting noisy merit values.

The existing unrestricted-focus optimum for this glass has c3 and rear
thickness centre at r3focus, f=101. r3limit has those same physical c3 and
thickness. The f slope and shared sensor gain are evaluated at its own data.
"""
from r3_region import *
from r3_glass import catalog,load


def run(tag='r3fixedlimit'):
    iv.REAL=np.float64
    iv.sine_cosine.cache_clear()
    total=read('runs/r3enclosed0_64.json')
    assert total['complete'] and total['roots']==1125749 and total['distinct_opposite_order']==1125750
    assert total['materials']==1501 and total['polynomial_pairs']==len(total['polycheck'])
    assert all(y['control_minimum']>total['threshold']for y in total['polycheck'])
    status=read('runs/r3regionref.json')
    ref=total['reference']
    assert ref['region']==sha256(Path('runs/r3regionref.json').read_bytes()).hexdigest()
    assert status['reference']=='r3focus' and status['hash']==sha256(Path('runs/r3poly6.json').read_bytes()).hexdigest()
    assert status['gain_interval']==ref['gain_interval']
    tag0='r3limit'
    before=report('r3focus')
    new=report(tag0)
    cert=read('runs/r3limit_cert.json')
    assert cert['candidate']==tag0 and cert['candidate_locked']==new['score']
    assert cert['candidate_interval'][1]<total['threshold']and new['official']and new['eligible']
    old=exact(before);x=exact(new)
    assert x[:6]==old[:6] and old[7]<x[7]<Q(101)
    assert load(tag0)[1].tolist()==load('r3focus')[1].tolist()==status['material_index']
    assert new['prescription']['stop_surface']==before['prescription']['stop_surface']==0
    test=Cap3(tag0)
    dz=101-x[7]
    frame=read('runs/r3poly6.json')['frame']
    assert all(abs(t)<=Q(w)for t,w in zip(rational_solve(frame,[Q(0),Q(0),-dz]),status['local_extent']))
    ref=test.get((x[2],x[5],Q(101)),(0.,0.,hi(dz)))
    G0=ref[3];H=ref[-1]
    assert G0.h[2]<0.
    test.get((x[2],x[5],x[7]),np.zeros(3))
    b,c=test.detector[:2]
    assert c.l>0.
    impact=b+c*iv.bracket(x[6])
    autofocus=Q(2500,9)*mag(impact)**2/rat(c.l)
    # R(f0)-R(101) with R minimized over the common sensor.
    lower=-dz*Q(G0.h[2])+dz*dz*Q(H.l[2,2])/2
    focal=-dz*Q(G0.l[2])+dz*dz*Q(H.h[2,2])/2
    shape=Q(status['gain_shape'])
    upper=focal+autofocus+shape
    oldgain_lower=Q(status['gain_interval'][0])-upper
    oldgain_upper=Q(status['gain_interval'][1])-lower
    assert 0<lower<=focal<=upper<Q(2.30e-16)
    test0=read('runs/r3limit_analysis.json')
    assert Q(test0['real_gain_interval'][0])<oldgain_lower<=oldgain_upper<Q(test0['real_gain_interval'][1])
    answer=dict(point=tag0,material=status['material_index'],assumptions=total['restrictions'],
         source=sha256(Path('runs/r3enclosed0_64.json').read_bytes()).hexdigest(),
         interval=[lo(lower),hi(upper)],focal=[lo(lower),hi(focal)],sensor=hi(autofocus),shape=hi(shape),
         centre_to_limit=[lo(oldgain_lower),hi(oldgain_upper)],old_to_optimal=status['gain_interval'],
         threshold=total['threshold'],catalog_count=len(catalog()))
    print(answer['interval'],answer['centre_to_limit'],answer['sensor'],answer['shape'])
    Path('runs/'+tag+'.json').write_text(json.dumps(answer,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':run(*sys.argv[1:])

