"""Exact scalar checks for the exclusion of reversed-dispersion pairs
with h_F,h_C negative. Incorporates clear aperture, distortion, real rays,
one common spherical cap and the common physical sensor.
"""
from d5_cross import *
def run(tag='d5_reversal'):
    theta3()
    L={i:tuple(map(Q,G[i]))for i in unique}
    H={i:[(F-C)/(r-1) for r in (F,n,C)]for i,(F,n,C)in L.items()}
    rank=sorted((v[1],i) for i,v in H.items())
    flips=[]
    # Distinct d-line Abbe values; endpoint inversion using a second
    # independent scan. Include both orders of each unordered pair.
    assert len(set(a[0]for a in H.values()))==len(L)
    assert len(set(a[1]for a in H.values()))==len(L)
    order={j:i for i,j in enumerate(sorted(L,key=lambda j:H[j][0]))}
    for a,(vi,i) in enumerate(rank):
        for vj,j in rank[a+1:]:
            if order[j]<order[i]:flips.extend([(i,j),(j,i)])
    assert len(flips)==90
    old=json.load(open('runs/d4PupilFull_constants.json'))
    assert {(names[i],names[j])for i,j in flips}==set(map(tuple,old['exceptions']))
    X=Q(6257)
    eps=Q('.100000001')
    z={}
    def record(key,w,limit,i,j):
        assert w<limit,(key,w,limit)
        if key not in z or w>z[key][0]:z[key]=(w,i,j,limit)
    for i,j in flips:
        F,n,C=L[i]
        M,m,N=L[j]
        a=H[i];b=H[j];q=b[0]/a[0]
        assert (a[0]-b[0])*(a[1]-b[1])<0
        assert q-1 and (a[0]-b[0])*(a[2]-b[2])>0
        for k in (0,2):
            w=(L[i][k]-1)
            record('power_coefficient',abs(1-b[k]/a[k])*(w+1+X*w),1,i,j)
        delta=abs(1-q)/q
        record('delta',delta,Q('.00031'),i,j)
        record('delta_times_index',delta*(F-1),Q('.00016'),i,j)
        record('ratio_inv',(M-1)/(F-1),Q('1.6'),i,j)
        # Strict negativity of L_k using the common d<=20m assumption.
        R=(1+b[2])*(1+eps/11)
        record('rear',eps/b[0]+20000*(R-1)**2/(4*R*M*N),11,i,j)
    mlo=Q('1.42');mhi=Q('2.16');K=Q('.29')
    assert min(t[2]for t in L.values())>mlo and max(t[1]for t in L.values())<mhi and max(t[0]for t in L.values())<Q('2.21')
    assert 1-1/mlo>K
    T=Q(20000);R0=Q('6.2499')
    Hmin=(Q('.05233')-2*mhi/(X-2))/mhi*X*K-1
    assert Hmin>40 and (1+1/Hmin)/(X*K)<Q('.001')
    # s_i=(n_i-1) W_i. Every |s_i| * R is between .4 and 1.3.
    assert (mlo-1)*Q('.999')>Q('.4') and Q('1.21')*Q('1.001')<Q('1.3')
    assert Q('.00031')*Q('1.3')/Q('.4')<Q('.002')
    a=Q('.00016')*Q('1.001')/Q('.998')**2
    assert a<Q('.0002')
    assert Q('.999')/Q('1.6')/Q('1.002')-a/K>Q('.5')
    U=Q('.0004');blank=T*U
    assert blank<40*Q('.998')*R0
    # Any real internal slope inside the rear glass. The angle at a
    # vertex chief is continuous in transverse optical momentum.
    p=mhi*2*U/(1-2*U)
    assert p<Q('.0018')
    B=Q('.995')*99*Q('.05233')*(1-p*p)/p
    assert B>2800
    # If any d ray in the outer 3/4 of the axial pupil hit within
    # 1 mm of axis, its output transverse momentum would be below v.
    v=(blank+1)/(2800-blank)
    required=R0/(2*101)
    allowed=p+v+(mhi-1)*v/(1-v*v)
    assert allowed<required
    out=dict(count=len(L),reversed=len(flips),sha=hashlib.sha256(np.array(G[unique],'<f8').tobytes()).hexdigest(),
             limits={k:[float(r),names[i],names[j],float(l)]for k,(r,i,j,l)in z.items()},
             H_min=float(Hmin),R_over_d_max=float(a),mech_radius_mm=float(blank),rear_p_max=float(p),
             sensor_distance_min_mm=float(B),p_to_hit_1mm=float(v),exit_refraction_required=float(required),
             exit_refraction_allowed=float(allowed),axial_score_min=float(Q(2500,27)))
    print({k:v for k,v in out.items()if k not in ('sha','limits')},flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
