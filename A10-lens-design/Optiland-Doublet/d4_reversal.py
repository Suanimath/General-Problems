"""A sign-free entrance-pupil certificate for regular positive-height doublets.

All catalogue constants are evaluated on the exact rational values of the
binary64 F,d,C data. A continuous near-axis theorem, not a bound on RMS.
"""
from d4_invariant import *
from fractions import Fraction
from collections import Counter
from hashlib import sha256

def frac(v):return Fraction.from_float(float(v))
def cert(v):return dict(value=float(v),numerator=str(v.numerator),denominator=str(v.denominator))
def note(v,i,j,k):
    return dict(**cert(v),glass=names[i],rear=names[j],line='FdC'[k])

def constants(tag='d4PupilBound',X='60',Y='1800',Dmin='20',rear='10000',tol='.1'):
    # X=t*abs(c2); Y=t*gap*c2^2; rear is second thickness in mm.
    X,Y,Dmin,rear,tol=map(Fraction,(X,Y,Dmin,rear,tol))
    assert X>=0 and Y>=0 and rear>0 and Dmin>tol>0
    lib=list(map(int,unique))
    data={};rank=[];lower={};upper={};bounds=[]
    for i in lib:
        n=list(map(frac,G[i]));assert n[0]>n[1]>n[2]>1
        diff=n[0]-n[2]
        a=[diff/(v-1)for v in n]
        assert a[2]==a[0]/(1-a[0])
        data[i]=(n,a)
        rank.append((a[1],i))
        for k in (0,2):
            if k not in lower or lower[k][0]>a[k]:lower[k]=(a[k],i)
            if k not in upper or upper[k][0]<a[k]:upper[k]=(a[k],i)
        R=(1+a[2])*(1+tol/Dmin)
        gamma=(R-1)**2/(4*R*n[0]*n[2])
        # use either the catalogue-specific beta or a uniform one, never
        # a sampled average. The F-line beta is smaller than the C-line.
        bounds.append((tol/a[0]+rear*gamma,i,gamma))
    b,i,gam=max(bounds)
    maxRear=min(((Dmin-tol/data[j][1][0])/u,j)for z,j,u in bounds)

    # First glass sign change. For each possible front glass the upper
    # expression is convex in the rear beta so just two extrema suffice.
    worst=[];Ymax=[]
    for i in lib:
        n,a=data[i];dn=n[0]-n[2];dv=dn/(n[0]*n[2])
        for k in (0,2):
            for beta,j in (lower[k],upper[k]):
                q=beta/a[k]
                lin=abs(1-q)*a[2-k]*(1+X*dv)
                mult=q*dn**2/(4*n[0]*n[2])
                worst.append((lin+mult*Y,i,j,k))
                Ymax.append(((1-lin)/mult,i,j,k))
    # The endpoints have exactly the same order because the map
    # a_F -> a_C=a_F/(1-a_F) is strictly increasing. Test d order
    # inversions using ranks then re-check the exceptional pairs exactly.
    labels=sorted(set(a[0] for n,a in data.values()))
    indices={v:i for i,v in enumerate(labels)}
    arr=sorted((a,indices[data[i][1][0]],i)for a,i in rank)
    ords=[k for _,k,_ in arr]
    reverse=[];Xmax=[];bad=[];ties=0
    for p,(ad,label,i)in enumerate(arr):
        for q in range(p):
            if ords[q]<label:continue
            if arr[q][0]==ad:continue
            if ords[q]==label:ties+=2;continue
            j=arr[q][2]
            for l,r in ((i,j),(j,i)):
                n,a=data[l];m,beta=data[r]
                assert (a[0]-beta[0])*(a[1]-beta[1])<0
                assert (a[2]-beta[2])*(a[1]-beta[1])<0
                bad.append((l,r))
                for k in (0,2):
                    delta=abs(1-beta[k]/a[k])
                    reverse.append((delta*(n[k]+X*(n[k]-1)),l,r,k))
                    Xmax.append(((1/delta-n[k])/(n[k]-1),l,r,k))
    assert len(bad)==len(set(bad))

    out=dict(data_sha256=sha256(np.asarray(G[lib],'<f8').tobytes()).hexdigest(),N=len(lib),
       X=cert(X),Y=cert(Y),D_min_mm=cert(Dmin),t2_max_mm=cert(rear),tolerance_mm=cert(tol),
       eligible_different_abbe=len(lib)**2-sum(v*v for v in Counter(a for a,_ in rank).values()),
       beta_F_min=cert(lower[0][0]),beta_C_max=cert(upper[2][0]),
       rear_bound=dict(**cert(b),glass=names[max(bounds)[1]],margin=cert(Dmin-b)),
       rear_limit=dict(**cert(maxRear[0]),glass=names[maxRear[1]]),
       flip_bound=note(*max(worst)),flip_limit_Y=note(*min(Ymax)),
       reversed_order=len(bad),endpoint_ties=ties,wrong_bound=note(*max(reverse)),
       wrong_limit_X=note(*min(Xmax)),exceptions=[(names[i],names[j])for i,j in bad],
       passed=bool(max(worst)[0]<1 and max(reverse)[0]<1 and b<Dmin))
    print('rational',len(lib),len(bad),ties, 'X Y',float(X),float(Y),flush=True)
    for key in ('rear_bound','rear_limit','flip_bound','flip_limit_Y','wrong_bound','wrong_limit_X'):
        t=out[key]
        print(key,t['value'],t['glass'],t.get('rear',''),t.get('line',''),flush=True)
    print('certified',out['passed'],flush=True)
    P.joinpath(tag+'_constants.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
    return out



def inspect(x,L,settings):
    # Independent ray columns at the d line. No pupil transformation,
    # optimization, surface movement or new prescription is performed.
    spectra=set(map(tuple,G[unique]))
    assert all(tuple(v) in spectra for v in np.unique(L.reshape(-1,3),axis=0))
    z=analyze(x,L,True)
    n,m=L[...,0,:],L[...,1,:]
    t,g,d=(10*x[...,j]for j in (3,4,5))
    c1,c2,c3=(x[...,j]*.01 for j in (0,1,2))
    X=t*np.abs(c2);Y=t*g*c2**2
    def f(k):return settings[k]['value']
    a,b=z['alpha'],z['beta']
    D=z['focus'];p=z['p'];u=z['u']
    h=z['bend'];B=z['field'];A=z['heights']
    w=z['slope']
    order=(a[...,1]-b[...,1])*u[...,1]>0.
    regular=(t>0)&(g>=0)&(d>0)&order&(p[...,0]*p[...,2]>0.)&(A[...,2]>0.)
    colour=(np.minimum(D[...,0],D[...,2])>=f('D_min_mm'))&(abs(D[...,0]-D[...,2])<=f('tolerance_mm'))
    zone=(X<=f('X'))&(Y<=f('Y'))&(d<=f('t2_max_mm'))
    valid=regular&colour&zone
    # Final and internal surface shifts, in actual first-column order.
    r,c=np.ones_like(c1),np.zeros_like(c1)
    B0,D0=c.copy(),r.copy()
    chain=[];mov=[]
    for i,(k,l,npre,npost) in enumerate([(c1,t,1.,n[...,1]),(c2,g,n[...,1],1.),(c3,d,1.,m[...,1])]):
        c=c-(npost-npre)*k*r
        D0=D0-(npost-npre)*k*B0
        r=r+l*c/npost
        B0=B0+l*D0/npost
        chain.append(r);mov.append(-B0/r)
    hh=np.stack(chain,-1);shift=np.stack(mov,-1)
    alt=z['alt']
    # Use a direct evaluation of the front side of the identity.

    U=t*c1*c1*(n[...,0]-1.)/n[...,0]*(n[...,2]-1.)/n[...,2]
    flip=(u[...,0]*u[...,2]<=0.)
    wrong=(a[...,0]-b[...,0])*u[...,1]<=0.
    neg=(h[...,0]<0.)&(h[...,2]<0.)
    rear_negative=(w[...,0]*w[...,2]<0.)
    assert np.all(hh[valid]>0.) and np.all(shift[valid]<0.)
    assert not np.any(valid&(flip|wrong))
    assert np.allclose(hh[valid],A[valid],rtol=5.e-11,atol=1.e-10)
    assert np.allclose(shift[valid],alt[valid],rtol=2.e-9,atol=2.e-8)
    margins=[]
    for k,j in [(0,2),(2,0)]:
        q=b[...,k]/a[...,k]
        L0=U+(q-1.)*u[...,k]*h[...,j]+q*g*u[...,0]*u[...,2]
        assert np.all(L0[valid]<0.)
        margins.append(-L0[valid])
        f1=flip&regular&zone
        assert np.all(L0[f1]>=U[f1]*(1-f('flip_bound'))-1.e-12)
        f2=neg&wrong&~flip&regular&zone
        assert np.all(L0[f2]>=U[f2]*(1-f('wrong_bound'))-1.e-12)
    return dict(count=len(x),valid=int(valid.sum()),old_and_new=int((valid&z['covered']).sum()),
                extra=int((valid&~z['covered']).sum()),valid_with_negative_rear_product=int((valid&rear_negative).sum()),
                extra_with_full_power_signs=int((valid&~z['covered']&z['bits']['material_order']&z['bits']['positive_foci']).sum()),
                old_only=int((~valid&z['covered']).sum()),positive_shift_observed=int((shift>0).any(-1).sum()),
                positive_shift_in_zone=int(((shift>0).any(-1)&valid).sum()),
                max_shift=float(np.max(shift[valid]))if np.any(valid) else None,
                min_strict_gap=float(np.min(margins))if np.any(valid)else None,
                regular_front_flip=int((regular&flip&zone).sum()),regular_front_reversed=int((regular&wrong&zone).sum()))


def test_products(settings):
    n=G[unique]
    assert sha256(np.asarray(n,'<f8').tobytes()).hexdigest()==settings['data_sha256']
    m=n[::-1];N=len(n)
    tau=settings['tolerance_mm']['value']
    # Algebraic unit tests, not physical lenses: make the final
    # curvature attain the negative minimum of the rear quadratic.
    D0=settings['D_min_mm']['value']
    K=(m[:,[0,2]]-1.)*np.array([D0+tau,D0])
    k1,k2=K.T
    c4=-(k1+k2)/(2.*k1*k2)
    prod=(1.+k1*c4)*(1.+k2*c4)
    expect=-(k1-k2)**2/(4.*k1*k2)
    assert np.all(prod<0.) and np.max(abs(prod-expect))<1.e-15
    # At the midpoint of the reduced first dispersion, put the gap
    # momentum zero. The two endpoints have precisely opposite signs.
    K=(n-1.)/n
    t=100.
    c1=.5/(t*K[:,[0,2]].mean(axis=1))
    c2=2.*c1
    h=1.-t*c1[:,None]*K
    u=(h*c2[:,None]-c1[:,None])*(n-1.)
    assert np.all(u[:,0]*u[:,2]<0.)
    U=t*c1*c1*K[:,0]*K[:,2]
    diff=n[:,0]-n[:,2]
    limit=t*c2*c2*diff**2/(4*n[:,0]*n[:,2])
    check=-u[:,0]*u[:,2]/U
    assert np.allclose(check,limit,atol=1.e-15,rtol=1.e-11)
    return dict(first_pairs=N,negative_final_products=N,synthetic_only=True,
        max_front_absolute_error=float(np.max(abs(check-limit))),
        max_rear_absolute_error=float(np.max(abs(prod-expect))))


def replay(tag='d4PupilFull'):
    ref=json.loads(P.joinpath(tag+'_constants.json').read_text())
    assert ref['passed']
    out=dict(test=test_products(ref),cases={},archive={})
    for name in ('r3limit','d4plane10','d4plane0','d4exp1','d4exp2','d4alt','d4sag','d4sagCap','d4sagRel',
                 'd4contractI','d4contractR','d4stop1','d4stop2','d4stop4'):
        x,i,s=load(name)
        L=G[i]
        y=analyze(x,L,True)
        t,g,d=x[3:6]*10.
        row=inspect(x[None,:],L[None],ref)
        row.update(t=t,gap=g,t2=d,X=t*abs(x[1]*.01),Y=t*g*(x[1]*.01)**2,heights=y['heights'].tolist(),
                   D=y['focus'].tolist(),shifts=y['shift'].tolist(),actual_stop=int(s))
        out['cases'][name]=row
        print(name,row['valid'],row['D'][0],row['max_shift'],flush=True)
    sums={}
    for key in ('d4Rev','d4RevGo','d4Neg','d4IX0','d4TX0','d4IXF','d4IXR','d4TXF','d4TXR','d4C0',
                'd4E0','d4warm','d4NeoHold','d4NeoCap','d4NeoFree','d4Union','d4TRabc','d4TXab','d4TIa'):
        a=np.load('models/'+key+'.npz')
        row=inspect(a['z'],G[a['I']],ref)
        out['archive'][key]=row
        for k,v in row.items():
            if type(v)==int:sums[k]=sums.get(k,0)+v
    out['sums_not_unique']=sums
    print(out['test'],sums)
    P.joinpath(tag+'_verification.json').write_text(json.dumps(out,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':
    {'constants':constants,'replay':replay}[sys.argv[1]](*sys.argv[2:])

