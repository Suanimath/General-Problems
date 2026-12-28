"""Construction from conjugate conditions. For each glass pair solve three
equal Gaussian powers and focuses, plus two named optical conditions.
No local adjustments to radii, gaps, thicknesses or materials.
"""
from r3_ideal import *


def freeze(h,y,K):
    P,R,d1,d,L,E=K
    w=h*y
    g=w*d-y*L
    c1=(1-h)/g
    c2=(P/h-1)/g
    c0=c1*(1-y)-w*R/g
    U=g*w*d1/(P/h-1+y*E-w*d1)
    A=1-w*d-U
    c3=(1+w*d1/U)/A
    return (c0,c1,c2,c3,y/c0,g,U),A,U


def quadratic(a,b,c,sgn):
    s=cp.copysign(cp.sqrt(cp.maximum(0.,b*b-4.*a*c)),b)
    z=-.5*(b+s)
    return cp.where(b*b>=4.*a*c,(z/a if sgn>0 else c/z),cp.nan)


def beam(K,n,m,A,rho):
    P,R,d1,d,L,E=K
    w=(1.-A)*(rho-1.)/(d1+(rho-1.)*d)
    U=1.-A-w*d
    return chart2(K,A,U),A,U


def petz(K,n,m,h,sgn):
    P,R,d1,d,L,E=K
    b=(P/h-1.)
    a=1.-h+h*R
    # N=(1-w*d)*B-w*d1*g, B=b+y*(E-h*d1)
    B=E-h*d1;C=h*(d*E-d1*L)
    J=L-h*d-B  # v1=-b+yJ
    q=(n-1.)/n*a;r=(m-1.)/m
    c2=q*C
    c1=-q*(B-h*d*b)+r*(J*B-b*C)
    c0=-q*b+r*(J*b-h*d*b*b)
    y=quadratic(c2,c1,c0,sgn)
    return freeze(h,y,K)


def generate(K,n,m,A0):
    P,R,d1,d,L,E=K
    # Six fixed response conditions. A at d equals the reference rear
    # height. Either plane rear, or v_d=0 before the fourth refraction.
    for name,rho in [('plane',0.),('collimated',-1./(m-1.))]:
        yield name,beam(K,n,m,A0,rho)
    ratio=((1.-1./n**3)/(1.-1./m**3))**(1./3.)
    for s in [-1,1]:
        # c2/c1 = the ratio that cancels pure x^3 with p=0.
        h=quadratic(ratio,-1.-ratio,P,s)
        for r in [-1,1]:yield 'cubic_petz',petz(K,n,m,h,r)
        # Rear face perpendicular to axis and made planar, i.e. v1=0
        a=P/h-1.
        B=E-h*d1
        y=a/(L-h*d-B)
        yield 'cubic_plane',freeze(h,y,K)
        # Axial ray travels parallel to axis within the second lens.
        y=-a/(B+m/(m-1.)*(h*d-L))
        yield 'cubic_collimated',freeze(h,y,K)
        # Keep fixed normalized back focus in addition to the cubic ratio.
        for r in [-1,1]:
            y=quadratic(-h*(d*E-d1*L),(1.-A0)*B-h*d*a,(1.-A0)*a,r)
            yield 'cubic_focus',freeze(h,y,K)


def check_cases(rows,typ,f):
    import math
    from r2_wave import terms
    rows=rows[np.argsort(rows[:,0])]
    checked=[]
    for r in rows[:32]:
        _,i,j,s=r[:4]
        I=np.array([i,j],dtype=int);s=int(s)
        n,m=[list(map(Q,G[a])) for a in I]
        A,U=map(Q,r[-2:])
        val=inverse(n,m,A,U)
        a,b=check(val,n,m)
        assert a[0]==a[1]==a[2]==A and b[0]==b[1]==b[2]==1
        c,t,g,u=val
        assert min(t,g,u)>0
        x=np.array([float(o)*100./f for o in c[:3]]+[float(o)*f*.1 for o in (t,g,u)]+[0.,.5,f-100.])
        err=float(max(abs(np.delete(x-r[4:13],6))))
        assert err<1.e-4
        y,rr,v=detector(cp.asarray(x[None,:]),cp.asarray(G[I][None,:,:]),cp.array([s],dtype=cp.int32),5)
        x=y.get()[0]
        rms,v,info=measure(x,I,s,5,0.)
        if v>1.e-10:continue
        assert abs(float(rr[0])-rms)<1.e-7
        _,P,_=terms(x,I)
        if typ.startswith('cubic'):
            lam=float(c[2]/c[1])
            assert abs(lam**3-float((1-1/n[1]**3)/(1-1/m[1]**3)))<1.e-6
        if 'petz' in typ:assert abs(P)<1.e-8
        if 'plane' in typ:assert abs(float(c[3]))<1.e-6
        if 'collimated' in typ:assert abs(float(1+c[3]*A*(m[1]-1)))<1.e-7
        checked.append(dict(rms_um=float(rms),names=[names[j]for j in I],slot=s,z=x.tolist(),
            gaussian_A=float(A),gaussian_U=float(U),Petzval_invmm=float(P),max_z_error=err,
            state=info.tolist(),equal_gaussian_power_and_height=True))
    return sorted(checked,key=lambda x:x['rms_um'])


def run():
    t0=time.monotonic()
    base=json.loads(Path('runs/r3ideal.json').read_text())
    f=base['f_mm'];A0=base['ratio_A']
    labels={};passed={};fail={}
    print(cp.cuda.runtime.getDeviceProperties(0)['name'],f)
    pool=cp.asarray(unique);index=cp.asarray(G)
    for j in range(0,len(pool),128):
        x=cp.repeat(pool[j:j+128],len(pool))
        y=cp.tile(pool,len(pool[j:j+128]))
        pair=cp.column_stack((x,y))[x!=y]
        n,m=index[pair[:,0]],index[pair[:,1]]
        K=glass(n,m)
        for name,(cc,A,U) in generate(K,n[:,1],m[:,1],A0):
            pace(cp)
            if name not in labels:labels[name]=[0]*5;passed[name]=[]
            def broad(x):
                return cp.full(len(n),x)if np.isscalar(x)else x
            A=broad(A)
            ok=cheap(cc,n,m,f)
            a=labels[name]
            a[0]+=len(n);a[1]+=int(ok.sum())
            ok=ok&(cp.maximum(abs(cc[0]),abs(cc[1]))<f/6.25)&(A>.59)&(A<50.)
            a[2]+=int(ok.sum())
            if not int(ok.sum()):continue
            # Apply the two non-equivalent legal end stop families.
            for side in (0,3):
                z=coords([x[ok]for x in cc],f)
                q=pair[ok];uu=U[ok];aa=A[ok]
                g=cp.ascontiguousarray(index[q])
                front=cp.where(z[:,0]>=0,10,0)
                back=cp.where(cc[3][ok]<=0,11,3)
                s=(front if side==0 else back).astype(cp.int32)
                for l in range(0,len(z),4096):
                    t=slice(l,l+4096)
                    xx,rr,v=detector(z[t],g[t],s[t],3)
                    good=(v<1.e-10)&cp.isfinite(rr)
                    rows=cp.column_stack((rr[good],q[t][good],s[t][good],xx[good],aa[t][good],uu[t][good])).get()
                    a[3+int(side==3)]+=len(rows)
                    if len(rows):passed[name].append(rows)
                    pace(cp)
        if j%512==0:print('group',j,labels)
    groups={}
    for key,lst in passed.items():
        if not lst:continue
        group=check_cases(np.concatenate(lst),key,f)
        if not group:continue
        groups[key]=group
        a=group[0]
        print(key,a['names'],a['rms_um'])
        save('r3_'+key,np.array(a['z']),np.array([names.index(o) for o in a['names']]),a['slot'],5,0.)
    print('final',labels)
    doc=dict(count_labels=['branches','element_signs','front_radius_and_BFD','front','back'],counts=labels,
        choices=groups,seconds=time.monotonic()-t0)
    Path('runs/r3conjugate.json').write_text(json.dumps(doc,indent=2)+'\n')


if __name__=='__main__':run()
