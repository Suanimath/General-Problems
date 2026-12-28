"""Complete the remaining continuous minimisation in physical coordinates.
The discrete cover is supplied by r3_planar.py. This step is independent of
the last-sphere change of variables and bounds the additional possible gain.
"""
from r3_cap2 import Test,summary
from r3_planar import *
from r3_cert import FixedF
from r2_tight import exterior


def rat(a):return Q(float(a))
def mag(a):return max(-rat(a.l),rat(a.h))
def hi(a):return iv.bracket(a).pair()[1]
def lo(a):return iv.bracket(a).pair()[0]


def run(source='r3senall',target='r3exitproof',du=.065,df=.030):
    iv.REAL=np.float64
    tag='runs/'+source
    bound=read(tag+'_planar.json')
    assert bound['sha256']==sha256(Path(tag+'.npz').read_bytes()).hexdigest()
    assert sum(bound['status'])==bound['alternative_boxes'] and not bound['status'][0]
    assert bound['threshold']==LIMIT
    key=bound['reference'];info=report(key)
    assert info['official'] and info['eligible'] and info['score']<LIMIT
    x=exact(info)
    ref=read('runs/'+key+'_cert.json')
    assert ref['candidate']==key and ref['candidate_locked']==info['score']
    loc=(x[5],Q(101))
    r=bound['regular_extent']
    assert max(abs(Q(u)-x[5]) for u in r['thickness'])<Q(du)
    assert 101-Q(r['focal'][0])<=Q(df)
    assert 0<101-x[7]<Q(df)
    t=Test(key)
    assert np.array_equal(t.g,np.array([k['refractive_indices_FdC']for k in info['geometry']['elements']]))
    assert np.all(t.nodes[:,2]>0.)
    v=t.get(loc,(du,df))
    E,_,B,G0,Gbar,H=v
    assert t.detector[3].l>0.
    assert np.array_equal(H.l.T,H.l) and np.array_equal(H.h.T,H.h)
    # Integrate the second derivative on every line from (u*,101).
    # Complete the square in |u-u*|. Concavity of the reduced quadratic
    # in focal length is allowed if its linear term suffices.
    A=rat(H.l[0,0]);L=mag(H[0,1]);C=rat(H.l[1,1])
    assert A>0
    h=mag(G0[0])
    radius=hi(h/A+Q(1,10**14))
    assert h<A*rat(radius) and radius<du
    schur=C-L*L/A
    margin=-rat(G0.h[1])-L*rat(radius)+min(0,schur)*rat(df)/2
    print('radius',radius,'H',float(A),float(L),float(C),'slope',float(margin))
    assert margin>0
    # Ambient feasible neighbourhood of the uniquely minimising triple.
    # t.detector[2] is the optimal defocus measured from Gaussian BFL.
    q=t.get(loc,(radius,0.))
    shift=t.detector[2]
    alpha=hi(max(abs(rat(shift.l)-x[6]),abs(rat(shift.h)-x[6])))
    frame=np.zeros((8,8));frame[5,5]=radius;frame[6,6]=alpha
    geom=FixedF(info,frame,1.).feasibility(0.)
    # Profile at the exact reopened prescription. The sensor coordinate
    # enters linearly at each ray. Bound the tiny score decrease without
    # subtracting two numerically almost equal interval objectives.
    q0=t.get((x[5],x[7]),(0.,0.))
    b,c=t.detector[0],t.detector[1]
    assert c.l>0.
    err=b+c*iv.bracket(x[6])
    focus=2500*mag(err)**2/(9*rat(c.l))
    gain_u=h*h/(2*A)
    eps=101-x[7]
    gain_f=eps*mag(G0[1])+eps*eps*mag(H[1,1])/2
    gain=gain_u+gain_f+focus
    guaranteed=-eps*rat(G0.h[1])+eps*eps*C/2
    assert 0<guaranteed<=gain
    score=ref['candidate_interval']
    results=[lo(Q(score[0])-gain),hi(Q(score[1])-guaranteed)]
    assert results[1]<LIMIT
    print('gains',float(focus),float(gain_u),float(gain_f),[lo(guaranteed),hi(gain)])
    print('defocus',shift.pair(),'BFD',geom['bfd_mm'],'optimum',results)
    data=dict(source=source,reference=key,report_hash=sha256(Path('models/'+key+'.report.json').read_bytes()).hexdigest(),
              threshold=LIMIT,center_u=iv.bracket(x[5]).pair(),center_f=101.,half_widths=[du,df],
              enclosure=summary(v),H_uu_lower=lo(A),H_uf_magnitude=hi(L),H_ff_lower=lo(C),
              schur_lower=lo(schur),slope_margin=lo(margin),unique_thickness_radius=radius,
              optimal_defocus=shift.pair(),feasibility=geom,reference_interval=score,
              gain_sensor_upper=hi(focus),gain_thickness_upper=hi(gain_u),gain_focal_upper=hi(gain_f),
              gain_interval=[lo(guaranteed),hi(gain)],minimum_score_interval=results)
    Path('runs/'+target+'.json').write_text(json.dumps(data,indent=2)+'\n')


if __name__=='__main__':run(*sys.argv[1:3],*map(float,sys.argv[3:]))

