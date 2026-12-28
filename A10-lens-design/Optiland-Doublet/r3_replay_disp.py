"""A three-line obstruction and exact defect identity for any two isotropic
centered thick elements in air. Uses rational data from the official reports.
The ideal being tested is equal Gaussian focus AND equal plate scale, not a
requirement of the competition.
"""
from r2_extended import extend
extend()
from base import G,unique,names
from fractions import Fraction as Q
from collections import Counter
from pathlib import Path
from math import comb
import json,itertools


def spectrum(n):
    f,d,c=n
    assert f>d>c>1
    s=(d-c)/(f-c)
    return s,s*f/d


def chart(n,m):
    s,S=spectrum(n)
    t,T=spectrum(m)
    return (T-s)*(S-t)/((S-s)*(T-t))


def readopt(path):
    d=json.loads(path.read_text())
    assert d['official'] and d['eligible'] and d['challenge']=='doublet'
    r=d['prescription']['surfaces']
    e1,e2=d['geometry']['elements']
    def curvature(i):
        rad=r[i]['radius_mm']
        return 1/Q(rad) if rad else Q(0)
    c=[curvature(e[k])for e in (e1,e2)for k in ('front_surface','back_surface')]
    t,u=[Q(e['center_thickness_mm'])for e in (e1,e2)]
    g=sum(Q(r[k]['thickness_after_mm'])for k in range(e1['back_surface'],e2['front_surface']))
    n,m=[list(map(Q,e['refractive_indices_FdC']))for e in (e1,e2)]
    return d,c,t,g,u,n,m


def relation(c,t,g,u,n,m):
    c0,c1,c2,c3=c
    s,S=spectrum(n);z,Z=spectrum(m)
    def L(y):return y[1]-(1-z)*y[2]-z*y[0]
    N=[v-1 for v in n];D=[(v-1)/v for v in n]
    X=L(N);Y=L(D)
    U=L([w*r for w,r in zip(m,N)]);W=L([w*r for w,r in zip(m,D)])
    h=1-g*c1;k=1+g*c2
    J=[[g*U,h*W],[k*X,-(c1-c2*h)*Y]]
    det=J[0][0]*J[1][1]-J[0][1]*J[1][0]
    M=(n[0]-n[2])**2*m[1]/(n[0]*n[2])
    target=chart(n,m)
    assert det==M*(S-s)*(Z-z)*(target-h*k)
    alpha=c0-c1+c1*c0*t
    y=c0*t
    lhs=[a*alpha+b*y for a,b in J]
    def ray(p,q):
        a=1-t*c0*(p-1)/p
        power=(p-1)*(c0-c1*a)
        b=a-g*power
        v=-power-c2*(q-1)*b
        A=b+u*v/q
        f=-v-c3*(q-1)*A
        return a,power,b,v,A,f
    a,p,b,v,A,F=map(list,zip(*(ray(l,r)for l,r in zip(n,m))))
    e1=L([w*r for w,r in zip(m,b)]);e2=L(v)
    assert lhs==[-e1,-e2-c2*e1]
    assert all(p[j]==alpha*N[j]-c1*y*D[j]for j in range(3))
    # Recover d-line response from F and C plus the two exact defects.
    Abar=((1-z)*m[2]*A[2]+z*m[0]*A[0])/m[1]
    vbar=(1-z)*v[2]+z*v[0]
    Fbar=-vbar-(m[1]-1)*c3*Abar
    dA=(e1+u*e2)/m[1]
    dF=-e2-(m[1]-1)*c3*dA
    assert A[1]-Abar==dA and F[1]-Fbar==dF
    assert alpha!=0 or y!=0
    cubic=[float((1-1/l**3)/(1-1/r**3))**(1/3)for l,r in zip(n,m)]
    return dict(partial=[float(x)for x in (s,S,z,Z)],spectral_target=float(target),
             geometry=float(h*k),factor_h=float(h),factor_k=float(k),
             determinant=float(det),exact_determinant_error=0,exact_defect_error=0,
             parameters=[float(alpha),float(y)],defects=[float(e1),float(e2)],
             d_minus_interpolated_efl_um=float(1000*(1/F[1]-1/Fbar)),
             d_minus_interpolated_bfd_um=float(1000*(A[1]/F[1]-Abar/Fbar)),
             actual_focus_mm=[float(x/y)for x,y in zip(A,F)],actual_efl_mm=[float(1/x)for x in F],
             F_to_C_bfd_um=float(1000*(A[0]/F[0]-A[2]/F[2])),
             F_to_C_efl_um=float(1000*(1/F[0]-1/F[2])),
             angular_cubic_ratio_FdC=cubic)


def catalog():
    idx=list(map(int,unique))
    N=[list(map(Q,G[k]))for k in idx]
    P=[spectrum(n)for n in N]
    degree=list(zip(*P))
    def collision(values):
        return sum(comb(k,2)for k in Counter(values).values())
    def spacing(y):
        order=sorted(range(len(y)),key=y.__getitem__)
        gap,j,k=min((y[k]-y[j],j,k)for j,k in zip(order,order[1:]))
        return dict(pair=[names[idx[j]],names[idx[k]]],separation=float(gap),positive=bool(gap>0))
    exactc=[tuple((1-1/n[j]**3)/(1-1/n[2]**3) for j in (0,1))for n in N]
    ranks={x:j for j,x in enumerate(sorted(set(itertools.chain.from_iterable(P))))}
    ends=[(ranks[a],ranks[b]) for a,b in P]
    pairs=Counter()
    for (l,h),(u,v) in itertools.combinations(ends,2):
        if l==u or h==v:label='one'
        elif h==u or v==l:label='zero'
        elif h<u or v<l:label='negative'
        elif (l-u)*(h-v)<0:label='above_one'
        else:label='zero_to_one'
        pairs[label]+=1
    assert sum(pairs.values())==comb(len(idx),2)
    return dict(spectra=len(idx),unordered_pairs=sum(pairs.values()),cases=dict(pairs),
             repeated_s=collision(degree[0]),repeated_S=collision(degree[1]),
             repeated_angular_triplet=collision(exactc),closest_s=spacing(degree[0]),closest_S=spacing(degree[1]))


def run():
    keys=['r3focus','r2edge','r3split0','r3split1','r3exit0','r3exit1','r2air1','r2air2','r2air4',
          'r2bond15','r2bond16','r2bond6','r2bond8','r2fit180','r2reverse','r2finite','r2silica',
          'r2quartz','plane','nominal','r2pair01','r2pair02','r2pair03','r2pair04','r2pair05']
    check=catalog()
    print(check)
    rows=[]
    for key in keys:
        d,*args=readopt(Path('models/'+key+'.report.json'))
        row=relation(*args)
        row.update(key=key,score=d['score']);rows.append(row)
    print('cases',len(rows),'current',rows[0])
    Path('runs/r3dispersion_fresh.json').write_text(json.dumps(dict(catalog=check,designs=rows),indent=2)+'\n')


if __name__=='__main__':run()

