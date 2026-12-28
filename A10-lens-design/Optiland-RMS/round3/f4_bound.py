"""Interval lower support in physical coordinates at one set of glasses.

Radii scale by 1+u_i, thicknesses change by 10 u_i mm, and the physical
stop radius changes by 6 u_24 mm. The image objective is that of the real
finite-ray model. Rounding of the competition program is not part of the bound.
"""
from f4_kkt import *
from fractions import Fraction as F
from math import factorial
import os
def compile_bound():
    args=['g++','-std=gnu++17','-O3','-march=native','-fPIC','-shared','-fno-fast-math','-fno-math-errno',
          '-ffp-contract=off','-frounding-math','f4_bound.cpp','-lquadmath','-o','runs/f4_bound.so']
    subprocess.run(args,check=True)
def trig(degree):
    # Rational enclosure by alternating arctan series, Machin's identity
    # and the sine and cosine Taylor expansions at zero.
    def ac(n):
        a=sum(F((-1)**k,(2*k+1)*n**(2*k+1))for k in range(32))
        return a,F(1,65*n**65)
    p,u=ac(5);q,v=ac(239)
    t=(16*p-4*q)*degree/180
    error=(16*u+4*v)*degree/180
    result=[]
    assert 0<=t<F(1,4)
    for sign in (1,0):
        value=sum((-1)**(k//2)*t**k/factorial(k) for k in range(sign,26,2))
        hi=float(value);lo=float(value-F(hi))
        # |sin'|, |cos'| <= 1. The Taylor remainder for t is bounded below 10^-29.
        assert error+F(1,4**26*factorial(26))+abs(value-F(hi)-F(lo))<F(1.e-29)
        result.extend([hi,lo])
    return result
def assemble(key,quad,eps,rim):
    from challenge_evaluator import pupil_quadrature,RIM_SPOKES,RIM_RADIUS
    report=json.loads(Path('models/'+key+'.report.json').read_text())
    loc=json.loads(Path('runs/'+key+'_local.json').read_text())
    p=report['prescription'];s=p['surfaces']
    assert report['eligible'] and report['official'] and p['stop_surface']==5 and len(s)==12
    lens=np.array([q['radius_mm']for q in s]+[q['thickness_after_mm']for q in s]+[p['stop_radius_mm']])
    glass=np.array([q['refractive_indices_FdC']for q in report['geometry']['elements']])
    angles=np.array([trig(i)for i in [0,7,10,12,14]])
    nodes=np.column_stack(pupil_quadrature(*quad))
    widths=np.r_[np.full(25,eps),np.full(2,80*eps+1.e-11)]
    prices=np.array(loc['mu2_per_reserve'])
    assert len(prices)==8 and min(prices)>0
    if rim=='full':
        polar=np.array([[0.,-1.],[0.,1.]])
    else:
        assert rim=='rule'and RIM_SPOKES==256
        h=(2*np.pi*np.arange(RIM_SPOKES)/RIM_SPOKES)[[192,64]]
        polar=np.column_stack((RIM_RADIUS*np.cos(h),RIM_RADIUS*np.sin(h)))
    return [lens,glass,angles,nodes,widths,prices,polar]
def solve(key='f4c',label='f4smoke',eps='1e-9',nr='2',nt='4',rim='rule',dual=False,paired=False,uniform=False):
    start=time.monotonic()
    quad=int(nr),int(nt)
    args=assemble(key,quad,float(eps),rim)
    if uniform:
        # Radius scales are the signed radii. Increase both divisions outward.
        mm=np.nextafter(float(eps),np.inf)
        units=np.r_[abs(args[0][:12]),np.full(12,10.),6.]
        args[4][:25]=np.nextafter(mm/units,np.inf)
        args[4][25:]=3.*mm+1.e-11
        assert np.all(args[4]>0)
    lib=ct.CDLL('runs/f4_paired.so' if paired else 'runs/f4_dual.so' if dual else 'runs/f4_bound.so');v=ct.c_void_p
    lib.lower.argtypes=[v]*4+[ct.c_int]+[v]*4
    out=np.zeros(200)
    assert all(u.dtype==float and u.flags.c_contiguous for u in args)
    ret=lib.lower(*[u.ctypes.data for u in args[:4]],len(args[3]),*[u.ctypes.data for u in args[4:]],out.ctypes.data)
    print('result',ret,'seconds',time.monotonic()-start,'prefix',out[:10],flush=True)
    assert ret==(88 if dual else 86)
    d=dict(key=key,scope='Fixed glasses and fixed stop surface, feasible vertex-connected physical rays on the certified aim branches. Real finite-sample score.',
          rings=quad[0],spokes=quad[1],rim=rim,rim_nodes=plain(args[-1]),width=float(eps),aim_halfwidth=float(args[4][-1]),
          score=plain(out[:2]),selected_rim=plain(out[2:4]),rear_dot=plain(out[4:6]),
          footprint=plain(out[6:10].reshape(2,2)),slacks=plain(out[10:26].reshape(8,2)),
          dual_reference=plain(out[26:28]),loss_radius=plain(out[28:30]),bound=plain(out[30:32]),
          center_max_aim_correction=float(out[32]),max_fixed_point_contraction=float(out[33]),
          max_self_map_ratio=float(out[34]),rays=int(out[35]),dual_gradient=plain(out[36:86].reshape(25,2)),
          prices=plain(args[5]),engine=digest(Path(os.environ['RELEASE'])/'challenge_evaluator.py'),
          target=digest('models/'+key+'.optiland.json'),report=digest('models/'+key+'.report.json'),
          local=digest('runs/'+key+'_local.json'),kernel=digest('runs/f4_paired.cpp' if paired else 'runs/f4_dual.cpp' if dual else 'f4_bound.cpp'))
    if dual:d.update(remainder=plain(out[86:88]))
    if uniform:
        d.update(width_unit="uniform physical halfwidth in mm",normalized_widths=plain(args[4][:25]))
    print('nominal',d['score'],'dual',d['dual_reference'],'loss',d['loss_radius'],'bound',d['bound'])
    print('contraction',d['max_fixed_point_contraction'],d['max_self_map_ratio'],'rays',d['rays'])
    assert np.isfinite(out).all() and d['rays']==15*np.prod(quad)+30
    assert label.startswith('f4')
    write(label,d)
if __name__=='__main__':
    if sys.argv[1]=='build':compile_bound()
    else:solve(*sys.argv[1:])
