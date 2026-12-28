"""Verify archived node existence proofs exactly, with no nonlinear solves."""
from pathlib import Path
from hashlib import sha256
from fractions import Fraction as F
import json,sys
from r3_cauchy_rule import gap,basis
import r3_spectralcheck as verify
from r3_twelve import solve


def read(path):return json.loads(Path(path).read_bytes())


def replay(doc,h):
    orig=verify.sp.COLOUR;stats=[]
    try:
        if h:verify.sp.COLOUR=basis(h)
        for t in doc['tests']:
            d=t['degree'];n,k,f,c=verify.sp.layout(t['code'])
            assert t['points']==n+k and d in (5,7,9)
            X=list(map(F,t['x']));assert len(X)==2*n+k
            J,r,l=verify.equations(t['code'],d,X)
            cols=t['free']
            assert len(cols)==len(set(cols))==len(r)==len(J)==len(t['inverse'])
            assert all(0<=j<len(X)for j in cols)
            P=[[row[j]for j in cols]for row in J]
            A=[list(map(F,row))for row in t['inverse']]
            assert all(len(z)==len(r)for z in A)
            step,err,lip=verify.norm(A,P,r,l)
            rad=F(t['radius']);e=err+rad*lip
            assert 0<rad<=F(1,10**13) and 0<=e<1 and step+e*rad<rad
            assert [step,err,lip,e]==[F(t[q])for q in ('step','defect','lip','slope')]
            assert min(X)>rad and max(X)<1-rad
            margin=min(abs(X[i]-X[j])for i in range(n)for j in range(i)if f[i]==f[j]and c[i]==c[j])
            assert margin==F(t['gap']) and margin>2*rad
            checked=verify.direct(t,(float(h or 2),0.,-1.))
            assert all(t['checks'][q]==checked[q]for q in ('total','centroid','profile'))
            stats.append([d,n+k,len(J),float(e)])
    finally:verify.sp.COLOUR=orig
    assert [s[0]for s in stats]==[5,7,9]
    return stats


def run():
    s=Path('runs/r3spectrum.json')
    first=read(s);last=read('runs/r3cauchy.json')
    for k,v in first['sources'].items():
        assert v==sha256(Path('runs/'+k+'.json').read_bytes()).hexdigest()
    assert last['source']==sha256(s.read_bytes()).hexdigest()and F(last['ratio'])==gap()
    assert solve()==read('runs/r3twelve.json')
    print('exact integer check',replay(first,None),replay(last,gap()))


if __name__=='__main__':run()

