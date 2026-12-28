"""Rational enclosure at fixed F/C cardinal data and over a neighborhood.

The cover is a partition of two continuous coordinates. This file never
samples the score, and neither estimates nor certifies a global RMS lower bound.
"""
from far_exclude import Q,reference_constants,lines,cert,Path,json,sys

def run(key='r2edge',nr=128,ng=80,*,vary=False):
    assert key.isidentifier() and nr>0 and ng>0
    path=Path('models')/(key+'.report.json')
    doc=json.loads(path.read_text())
    data=cert(path)
    assert data and data['chief_load']<1 and data['first_power_abs_lower_per_mm']>0
    front,rear=doc['geometry']['elements']
    n,m=[list(map(Q,j['refractive_indices_FdC']))for j in (front,rear)]
    nf,nd,nc=n;mf,md,mc=m
    t,d=[Q(j['center_thickness_mm']) for j in (front,rear)]
    s=doc['prescription']['surfaces']
    gap=sum(Q(s[j]['thickness_after_mm'])for j in range(front['back_surface'],rear['front_surface']))
    radii=[s[l[k]]['radius_mm']for l in (front,rear)for k in ('front_surface','back_surface')]
    c=[1/Q(r)if r else Q(0)for r in radii]
    a0,p,b0,A,F,B=lines(c,t,gap,d,nc,mc)
    ad,pd=lines(c,t,gap,d,nd,md)[:2]
    af0,pf,bf0,AF,FF,BF=lines(c,t,gap,d,nf,mf)
    assert F>0 and FF>0 and BF>=50 and Q('.04')<=A<=2 and abs(BF-B)<=Q('.1')
    assert doc['prescription']['stop_surface']==0
    assert doc['prescription']['stop_radius_mm']==6.25
    assert front['front_surface'] in (0,1)
    if front['front_surface']==1:
        assert s[0]['radius_mm'] is None and s[0]['thickness_after_mm']==0.
    d1=(nc-1)/(nf-nc);d2=(mc-1)/(mf-mc)
    q=d1/d2;R=A/AF;k=B/BF;delta=1/(d1*nf)
    ld=(nd-nc)/(nc-1)
    ed=(ad-1)*(a0-1)/(-t*p)
    assert pd/p==(ad+ld*(ad-ed))/a0
    kap=mf*d2;K=kap+1;lam=1+d2*(1-k)
    F0=F
    Rmax=R;Amax=A
    limits={}
    if vary:
        Fmin,Fmax=Q(1,102),Q(1,100)
        Bmin,Bmax=Q(70),Q(78)
        Rmin,Rmax=Q('.9998'),Q('1.0002')
        assert Fmin<=F<=Fmax and Bmin<=B<=Bmax and Rmin<=R<=Rmax
        A=Fmin*Bmin;Amax=Fmax*Bmax
        R=Rmin;F=Fmin
        lam=1-d2*Q('.1')/(Bmin-Q('.1'))
        limits=dict(C_efl_mm=[100,102],C_bfl_mm=[70,78],C_over_F_height=[.9998,1.0002],
                    max_abs_B_C_minus_B_F_mm=.1)
    H=1+kap*(1-R);h=R*mf/(q*nf);hmax=Rmax*mf/(q*nf)
    assert q<1 and lam>0 and H<=R*mf and h>H
    low=Q('.09')
    sl=Q('.052')
    coeff=1+(nc-1)/sl
    assert Q('.9985')**2+Q('.053')**2<1
    assert nc*nc-1<4 and Q('.9985')-Q('.053')*2>Q('.89')
    assert Q('.9985')-Q('.053')>Q('.945')
    J=Q('.89')*(nc-1)
    Y=Q('6.2499')
    high=min(Q(25),max(1,(h-A)/(h-H)))
    # Pre-rounding is outward. It only limits the size of exact denominators.
    den=10**12
    def down(v):return Q((v*den)//1,den)
    def up(v):return -down(-v)
    def span(L,U,k,n):
        return down(L+(U-L)*k/n),up(L+(U-L)*(k+1)/n)
    ext={};n=0;hit=0;hit2=0
    def record(field,value,i,j):
        if field not in ext or value>ext[field][0]:ext[field]=(value,i,j)
    eta=[span(Q(1),1/q,j,ng)for j in range(ng)]
    for i in range(nr):
        al,ar=span(low,high,i,nr)
        fl=down(al+delta*(al-1));fr=up(ar+delta*(ar-1))
        assert fl>0
        height=down(1+ld/nd*(1-1/al))
        pratio=down(height+ld*(height-(1-q)*(1+delta)))
        assert pratio>0
        P=up(ar*coeff-nc)
        if P<=0:continue
        area=max(al-1,1-ar,0)
        nominal=up(max(h+al*(H-h),hmax+al*(H-hmax)))
        if nominal<=0:continue
        tau=up(nc*(1-al)/(nc-1))
        y=down(area**2*(1+delta)/(P*fr))
        if y>=1-q:continue
        for j,(l,r) in enumerate(eta):
            # X=b_F/a_F, eta=b/a. The term 1-e/a_F is greater than qX.
            left=1-q*(l-1)/d1
            x=down(l/left)
            v=up(left*(1-y)-q*l)
            if v<=0:continue
            # L is an upper bound on B_0-A_C=Lambda D.
            L=up(r*nominal-R*mf*(l-1)*fl*x-A)
            if L<=0:continue
            bl=al*l;br=ar*r
            dist=max(bl-Amax,A-br,0)
            W=max(A*(1-L/(4*kap*K*A)),A+(A-br)/kap+K*dist*dist/(kap*L))
            U=down(q*lam*W/(Rmax*fr*v))
            if U<=0:raise ArithmeticError('non-positive lower bound')
            D=up(min(L/lam,mc*(br+Amax/U)))
            g=up((r-1)*ar/U)
            T=up(P/U)
            n+=1
            if al<=a0<=ar and l<=b0/a0<=r:
                hit+=1
                assert U<=-p/F0 and T>=t*F0 and g>=gap*F0 and D>=d*F0
                assert pratio<=pd/p
            record('minus_power_per_mm',-U*F,i,j)
            record('minus_d_power_per_mm',-U*F*pratio,i,j)
            record('front_mm',T/F,i,j)
            record('gap_mm',g/F,i,j)
            record('rear_mm',D/F,i,j)
            record('sum_mm',(T+g+D)/F,i,j)
            # Signed incidence of the upper meridional ray at the second
            # interface. Positive bend is needed for the J lower bound.
            P1=P
            if tau<1:
                for _ in range(3):
                    scale=Q('.945')*Y*U*F/P1
                    C=(1-sl+scale*J*tau)/(sl+scale*(1+J*(1-tau)))
                    Hbound=max(0,tau/(1-tau),C)
                    P1=min(P1,up(ar*(nc-1)*Hbound-nc*(1-ar)))
                    if P1<=0:break
            if P1<=0:continue
            T1=up(P1/U)
            if al<=a0<=ar and l<=b0/a0<=r:
                assert T1>=t*F0
                hit2+=1
            record('rim_front_mm',T1/F,i,j)
            record('rim_sum_mm',(T1+g+D)/F,i,j)
    assert n and hit and hit2
    rows={}
    for field,(z,i,j) in ext.items():
        val=up(z)
        if field.startswith('minus_'):
            field=field.replace('minus_', 'min_abs_');val=-val
        rows[field]=dict(bound=float(val),fraction=[val.numerator,val.denominator],box=[i,j])
    print(key,'range'if vary else 'fixed',nr,ng,n,{k:v['bound']for k,v in rows.items()},flush=True)
    return dict(key=key,limits=limits,grid=[nr,ng],boxes=nr*ng,possible=n,reference_cells=hit,bounds=rows)
if __name__=='__main__':
    assert reference_constants()['rational_checks']=='passed'
    keys=sys.argv[1:] or ['r2edge']
    rows=[run(k)for k in keys]
    rows.append(run(keys[0],vary=True))
    Path('runs/far_region.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')

