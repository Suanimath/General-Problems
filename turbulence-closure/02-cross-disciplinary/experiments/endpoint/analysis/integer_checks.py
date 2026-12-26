"""Exact finite checks of the proof witnesses and of both edge subtraction masks."""
from itertools import combinations, product


def box(k,p):
    return max(map(abs,p))<=k


def c2(k,p,q):
    """Twice the true symmetric coefficient, without the alias convention."""
    assert box(k,p) and box(k,q) and box(k,(p[0]+q[0],p[1]+q[1]))
    return (p[0]*q[1]-p[1]*q[0])*(p[0]**2+p[1]**2-q[0]**2-q[1]**2)


def rank_obstructions(k):
    assert k>=8 and not k%2
    p,q,r,s = (1,0),(0,1),(0,2),(2,0)
    for i,j in ((p,p),(q,q),(r,r),(p,q),(q,r)):
        assert c2(k,i,j)==0
        t,u = i[0]+j[0],i[1]+j[1]
        # A nonzero monomial at the same output.
        a = (0,1) if not u else (1,0) if not t else (2,1)
        assert c2(k,a,(t-a[0],u-a[1]))
    assert c2(k,p,r) and c2(k,q,s)

    def w(j):
        return k,j
    def v(j):
        return -(k//2),j
    for j in range(-k,k+1):
        assert c2(k,w(j),(-k,0 if j else 1))
    for t in range(-k,k+1):
        a = 1 if t>=0 else -1
        assert c2(k,(-k,t-a),(0,a))

    # A singular pencil direction cannot be shared by two different indices.
    small = (-4,-2,0,2,4,6)
    for t,s in combinations(small,2):
        if not s:
            s,t = t,s
        j,l = t//2,s-t//2
        assert not c2(k,v(j),v(j))
        assert c2(k,v(j),v(l)) == k*s*(t-s)**2//2 != 0
    for n in (0,1,2):
        for excluded in combinations(small,n):
            starts = [s for s in small[:-1] if s not in excluded and s+2 not in excluded]
            assert starts
            assert all((s if s>=0 else -s-2) in (0,2,4) for s in starts)

    # Intersections of reflection domains and the short-period contradictions.
    line = (-3,-1,1,3,5,7)
    for s in (0,2,4):
        for j in line[:-1]:
            assert box(k,w(s-j)) and box(k,w(j+2))
    assert not c2(k,w(1),(-k,1))
    for d in (2,4):
        assert all(j in line for j in (-1,1,d-1,d+1))
        assert c2(k,w(1+d),(-k,1-d))==8*k*d
    for t in range(0,9,2):
        I = (-1,1,3) if t<8 else (1,3,5)
        assert all(t-j in line for j in I)
        if t<8:
            assert all(j+2 in line for j in I)
    m = [[c2(k,v(2*i),v(2*j)) for j in range(3)] for i in range(3)]
    assert all(m[i][j]==4*k*(i-j)**2*(i+j) for i,j in product(range(3),repeat=2))
    return 2*m[0][1]*m[0][2]*m[1][2]


def alias_masks(k):
    """Only first inputs on a boundary can possibly fold to a retained output."""
    import numpy as np
    g = 3*k
    all_modes = np.arange(-k,k+1,dtype=np.int64)
    qx,qy = np.meshgrid(all_modes,all_modes)
    cases = folds = corners = active = 0
    for x,y in zip(qx.ravel(),qy.ravel(),strict=True):
        if max(abs(x),abs(y))!=k:
            continue
        sx,sy = x+qx,y+qy
        a,b = ((s+g//2)%g-g//2 for s in (sx,sy))
        keep = (abs(a)<=k)&(abs(b)<=k)
        vertical = (x==qx)&(a==-x)&(abs(x)==k)
        horizontal = (y==qy)&(b==-y)&(abs(y)==k)
        exact = (a==sx)&(b==sy)
        twice = vertical&horizontal
        alias = keep&~exact
        projected = -2*a*b*(x*qx-y*qy)+(a*a-b*b)*(x*qy+y*qx)
        assert (projected[twice]==0).all()
        assert ((keep*(1-vertical-horizontal+twice))==(keep&exact)).all()
        cases += a.size
        folds += int(alias.sum())
        corners += int(twice.sum())
        active += int(np.count_nonzero(projected[alias]))
    assert (folds,corners,active)==(12*k*k+12*k+8,4,12*k*k+4*k)
    return cases,folds,corners,active


if __name__=="__main__":
    for k in range(8,67,2):
        det = rank_obstructions(k)
        assert det!=0
        if k in (8,32,66):
            print("K",k,"witness determinant (twice-Euler matrix)",det)
    for k in (3,5,8,16,32):
        print("K",k,"ordered pairs with first input on edge, folds, double, active",*alias_masks(k))
    print("OK")
