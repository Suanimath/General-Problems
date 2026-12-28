"""An interior stationary point for shape at f=101, uniqueness on the R2 box.
We compare exact binary inputs with outward bounds. This concerns the real
finite-quadrature problem for two fixed catalog records and one physical stop.
"""
import ctypes as ct
import json
from fractions import Fraction as F
from pathlib import Path
import numpy as np
import r2_path as iv
from r2_tight import exterior
from r3_stationary import report, exact, read


def rational_solve(A,x):
    # A NumPy identity vector must not promote the augmented column
    # back to binary64 during elimination. Convert both sides together.
    mat = [list(map(F,a)) + [F(b)] for a,b in zip(A,x)]
    for j in range(len(mat)):
        k = next(k for k in range(j,len(mat)) if mat[k][j])
        mat[k],mat[j] = mat[j],mat[k]
        mat[j] = [e/mat[j][j] for e in mat[j]]
        for i in range(len(mat)):
            if i!=j:
                mat[i] = [e-u*mat[i][j] for e,u in zip(mat[i],mat[j])]
    return [row[-1] for row in mat]


def center(d,B):
    lib=ct.CDLL('./r2_enclose.so')
    lib.certify.argtypes=[ct.c_void_p]*6+[ct.c_int,ct.c_void_p]
    lib.certify.restype=ct.c_int
    surf=d['prescription']['surfaces'][1:]
    lens=np.array([s['radius_mm'] for s in surf]+[s['thickness_after_mm'] for s in surf])
    glass=np.array([g['refractive_indices_FdC'] for g in d['geometry']['elements']])
    angles=np.array([[p.pair() for p in iv.sine_cosine(a)] for a in [0.,1.5,3.]])
    x,y,w=iv.grid(16,64)
    nodes=np.column_stack((x,y,w/w.sum()))
    response=np.zeros((3+8*2+8*8,2))
    args=(lens,glass,B,np.zeros(8),angles,nodes)
    for a in args:assert a.flags.c_contiguous and a.dtype==np.float64
    ret=lib.certify(*[a.ctypes.data for a in args],len(w),response.ctypes.data)
    assert ret==response.size
    assert response[1,0]<=d['score']<=response[1,1]
    assert F(response[0,0])<=exact(d)[7]<=F(response[0,1])
    return response[3:11]


def make_path(d):
    last=d['prescription']['surfaces'][-1]
    return iv.PathCheck(d,last['radius_mm'],last['thickness_after_mm'])


class FixedF(iv.PathCheck):
    """Uniform feasibility test of the ball containing the stationary shape.
    Eliminate the last curvature algebraically, hence f=101 identically.
    """
    def __init__(self,d,B,r):
        s=d['prescription']['surfaces'][-1]
        super().__init__(d,s['radius_mm'],s['thickness_after_mm'])
        width=iv.Interval(-r,r)
        coords=exact(d)
        self.clear=np.array([9.,9.,11.1,11.1])
        lo=[]
        for j in range(7):
            x=iv.bracket(coords[j])
            for v in B[j,:7]:x=x+v*width
            lo.append(x)
        self.c=lo[:3]
        self.t=lo[3:6]
        a,v=iv.box(1.),iv.box(0.)
        ns=[iv.box(1.),self.n[1][1,0],iv.box(1.),self.n[3][1,0],iv.box(1.)]
        for j in range(3):
            v=v-a*(ns[j+1]-ns[j])*self.c[j]
            a=a+v*self.t[j]/ns[j+1]
        self.c.append((v+1./iv.box(101.))/(a*(1.-ns[3])))
        self.t.append(a*101.+lo[6])
        self.dc=self.dt=iv.box(0.)

    def paraxial(self,u):
        c,t=self.lens(u)
        h,v=iv.box(1.),iv.box(0.)
        for j in range(4):
            v=v-c[j]*(self.n[j+1]-self.n[j])*h
            if j<3:h=h+v*t[j]/self.n[j+1]
        f=iv.box(101.)
        assert (-1./v[1,0]).l<=101.<=(-1./v[1,0]).h
        color=(-h/v)[0,0]-(-h/v)[2,0]
        assert max(abs(color.l),abs(color.h))<.10 and t[3].l>=60.
        powers=[]
        for j in (0,2):
            n=self.n[j+1][1,0]
            powers.append((n-1.)*(c[j]-c[j+1]+(n-1.)*t[j]*c[j]*c[j+1]/n))
        V=[(k[1,0]-1.)/(k[0,0]-k[2,0]) for k in (self.n[1],self.n[3])]
        assert powers[0].h<0<powers[1].l and V[0].h<V[1].l
        return f,dict(efl_mm=f.pair(),epd_mm=12.5,bfd_mm=t[3].pair(),axial_FC_mm=color.pair(),
                      powers=[v.pair()for v in powers],abbe=[v.pair() for v in V])


def run(cand='r3focus'):
    old=report('r2edge')
    d=report(cand)
    for a,b in zip(d['geometry']['elements'],old['geometry']['elements']):
        for key in ('material','refractive_indices_FdC','catalog_file'):
            assert a[key]==b[key]
    for a in d,old:
        s=a['prescription']
        assert s['stop_surface']==0 and s['stop_radius_mm']==6.25 and a['eligible'] and a['official']
    box=read('runs/r2_certexact.json')
    assert box['at']=='r2edge' and (box['rings'],box['spokes'])==(16,64)
    B=np.array(box['frame'])
    assert np.all(B[-1]==np.eye(8)[-1]) and np.all(B[:,-1]==np.eye(8)[:,-1])
    q=rational_solve(B,[a-b for a,b in zip(exact(d),exact(old))])
    f0=exact(old)[-1]
    fnew=exact(d)[-1]
    assert 0<101-fnew<101-f0<F(box['delta_efl_mm'])
    assert max(map(abs,q[:7]))<F(box['radius'])
    G0=center(d,B)
    H=np.array(box['hessian_on_box'])
    mu=F(box['lambda_lower'])
    assert H.shape==(8,8,2) and np.all(H.transpose(1,0,2)==H)
    for j in range(7):
        assert F(H[j,j,0])-sum(F(max(abs(H[j,k]))) for k in range(7)if k!=j)>=mu>0
    gradf=box['gradient_on_box'][7]
    assert gradf[1]<0.
    # All comparisons here are exact inequalities over rationals, including
    # the membership of the translated ball in the old box.
    delta=101-fnew
    aa=[F(max(abs(row))) for row in G0[:7]]
    bb=[a+delta*F(max(abs(H[j,7]))) for j,a in enumerate(aa)]
    norm2=sum(b*b for b in bb)
    r=F(float(np.sqrt(float(norm2))/float(mu)*1.01))
    assert mu*mu*r*r>norm2 and max(map(abs,q[:7]))+r<F(box['radius'])
    gain_shape=norm2/(2*mu)
    gain_best=gain_shape+delta*F(-gradf[0])
    gain_least=delta*F(-gradf[1])
    print('ball',float(r),'lambda',float(mu),'f gap',float(delta),'gain',float(gain_best))
    geom=FixedF(d,B,float(r)).feasibility(0.)
    iv.REAL=np.longdouble
    iv.sine_cosine.cache_clear()
    assert np.finfo(iv.REAL).nmant>=63
    a=make_path(old).metric(0.)[0]
    b=make_path(d).metric(0.)[0]
    assert b.h<a.l and a.l<=old['score']<=a.h and b.l<=d['score']<=b.h
    lo=iv.bracket(gain_least).l
    hi=iv.bracket(gain_best).h
    target=exterior(b-iv.Interval(lo,hi))
    obj=dict(reference='r2edge',candidate=cand,reference_chart='runs/r2_certexact.json',
             comparison_points='exact fractions of evaluator prescription numbers',
             shape_and_f_step=[exterior(iv.bracket(x)) for x in q],
             efl_margin_mm=exterior(iv.bracket(delta)),new_gradient=G0.tolist(),
             gradient_on_101_slice_upper=[exterior(iv.bracket(x))[1] for x in bb],
             shape_lambda_lower=float(mu),gradient_f_enclosure=gradf,
             stationary_shape_ball_radius=float(r),upper_gain_shape=exterior(iv.bracket(gain_shape))[1],
             lower_remaining_gain=exterior(iv.bracket(gain_least))[0],
             upper_remaining_gain=exterior(iv.bracket(gain_best))[1],
             optimum_score_interval=target,reference_interval=exterior(a),candidate_interval=exterior(b),
             score_drop=exterior(a-b),geometry_at_stationary_shape=geom,
             reference_locked=old['score'],candidate_locked=d['score'])
    print('drop',obj['score_drop'],'target',target)
    Path('runs/'+cand+'_cert.json').write_text(json.dumps(obj,indent=2)+'\n')


if __name__=='__main__':run()

