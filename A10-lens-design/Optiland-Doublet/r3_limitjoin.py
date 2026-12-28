"""Relate the newer boundary prescription to the existing exclusion regions.

One-sided f and unrestricted sensor are part of the geometry, not two
additional optimizers. Recheck reference coordinates in exact arithmetic.
"""
from r3_glass import *
from r3_cert import rational_solve
import r3_oct_proof as octagon
import r3_focusshift as focus
from hashlib import sha256


def digest(path):return sha256(Path(path).read_bytes()).hexdigest()
def hi(x):return float(np.nextafter(float(x),np.inf))


def check(target='r3limit_region',joint=None,fixed=None):
    iv.REAL=np.float64
    iv.sine_cosine.cache_clear()
    x,y,w=iv.grid(16,64)
    assert np.array_equal(np.column_stack((x,y,w/w.sum())),pupil()[0])
    origin='r3oct4t';old='r3focus';candidate='r3limit'
    locked=read('runs/r3limit_locked.json')
    assert locked['file']==digest('models/'+candidate+'.optiland.json')
    a,b=report(old),report(candidate)
    for d in a,b:
        assert d['official']and d['eligible']and d['evaluator_version']=='2.1.0'
        assert d['prescription']['stop_surface']==0 and d['prescription']['stop_radius_mm']==6.25
    A,B=exact(a),exact(b)
    assert A[:6]==B[:6] and A[7]<B[7]<101
    ref=read('runs/r2_certexact.json')
    cert=read('runs/r3limit_cert.json')
    assert cert['reference_chart']=='runs/r2_certexact.json'and cert['reference']==ref['at']
    assert cert['candidate']==candidate and cert['candidate_locked']==b['score']
    assert cert['gradient_f_enclosure'][1]<0. and cert['shape_lambda_lower']>0.
    c=exact(report(ref['at']))
    q=rational_solve(ref['frame'],[u-v for u,v in zip(B,c)])
    for v,(l,h)in zip(q,cert['shape_and_f_step']):assert Q(l)<=v<=Q(h)
    radius=Q(cert['stationary_shape_ball_radius'])
    assert max(map(abs,q[:7]))+radius<Q(ref['radius'])and 0<101-c[7]<Q(ref['delta_efl_mm'])
    center=A[:7]+[Q(101)]
    results=[]
    for key in (origin,'r3oct4w'):
        arg=octagon.proof_inputs(key)
        pr=read('runs/'+key+'_proof.json')
        assert pr==octagon.bound(arg,*map(Q,pr['alpha']))
        desc=arg[1]
        width=[Q(u)*Q(pr['alpha'][int(i==7)])for i,u in enumerate(desc['extent'])]
        coords=rational_solve(desc['frame'],[u-v for u,v in zip(B,center)])
        r=max(abs(y)/r for y,r in zip(coords,width))
        assert r<1 and coords[7]<0
        # At f=101 the first seven columns equal those of the small
        # chart. The new stationary shape ball is inside this chart too.
        ball=rational_solve(desc['frame'],[u-v for u,v in zip(B[:7]+[Q(101)],center)])
        t=max((abs(y)+radius)/r for y,r in zip(ball[:7],width[:7]))
        assert ball[7]==0 and t<1
        results.append(dict(region=key,reference=digest('runs/'+key+'_proof.json'),
            relative_position_upper=hi(r),stationary_ball_fraction_upper=hi(t)))
    s=read('runs/r3sensor3.json')
    assert s['result']==focus.verify(s['model']) and s['model']['target']=='r3oct4w'
    assert s['result']['compared_to_smaller_box_lower']>=1.
    bound=cert['upper_remaining_gain']
    assert 0<bound<2.29e-16
    score=cert['candidate_interval']
    assert score[0]<b['score']<score[1]<.00430065
    data=dict(candidate=candidate,file=locked['file'],reference=old,restricted=results,
        centered_upper=bound,lower=cert['lower_remaining_gain'],free_sensor=digest('runs/r3sensor3.json'),
        origin=origin,old_proof=digest('runs/r2_certexact.json'),new_proof=digest('runs/r3limit_cert.json'),
        scoring_nodes=digest('runs/r3_pupil.npz'),scope='front tangent aperture, EPD 12.5, finite pupil')
    if joint:
        path='runs/'+joint+'.json'
        d=read(path)
        assert d['complete']and not d['remaining']and d['threshold']>score[1]
        assert d['upper_remaining_gain']==s['result']['upper_remaining_gain']
        incoming=read('runs/'+d['input']+'.json')
        assert incoming['origin']==origin and incoming['scale']==incoming['focus_scale']=='1'
        assert d['reference']==incoming['reference']and d['initial']==incoming['file']
        assert np.array_equal(catalog()[d['reference']],load(candidate)[1])
        data.update(joint_upper=bound,unrestricted_joint_sensor=True,coverage=digest(path))
    if fixed:
        path='runs/'+fixed+'.json'
        d=read(path)
        assert d['complete'] and d['threshold']>score[1]
        rf=d['reference']
        assert rf['tag']=='r3refcat' and rf['pairs']==rf['roots']==1
        assert d['roots']+rf['roots']==d['distinct_opposite_order']==1125750
        drop=read('runs/r3limit_analysis.json')['real_gain_interval']
        left=Q(rf['gain_interval'][1])-Q(drop[0])
        assert 0<left<Q(6.e-16)
        data.update(fixed_upper=hi(left),fixed_coverage=digest(path))
    print('scope',target,'focal gap',float(101-B[7]),'centered',bound,'joint',data.get('joint_upper'),'fixed',data.get('fixed_upper'))
    Path('runs/'+target+'.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':check(*sys.argv[1:])

