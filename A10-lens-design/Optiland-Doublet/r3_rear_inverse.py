"""Two-moment rear inverse. Use d-line power F, incident ray (b,r)
at the second glass, v the internal momentum after its first surface.
All formulas are homogeneous; no sign restriction or division by v.
"""
from r3_glass import *
from r3_moments import surfaces
from r3_pencil import data


def prefix(c,t,n):
    h,B,r,D=1+0*n,0*n,0*n,1+0*n
    S,C,L=0,0,0
    for j,(a,b)in enumerate(((1,n),(n,1))):
        i=r+a*c[j]*h;g=D+a*c[j]*B
        po=r-(b-a)*c[j]*h;D=D-(b-a)*c[j]*B
        w=h*(po/(b*b)-r/(a*a))
        S+=w*i*i;C+=w*i*g;L+=w*g*g
        r=po;h=h+t[j]*r/b;B=B+t[j]*D/b
    return h,r,B/h,S,C,L


def quad(front,m,F,S,C):
    b,r,t,s,k,_=front
    q=m-1
    d=C-k-t*(S-s)
    A=b*m*(m*m+m+1)*(r+F)
    B=A*m*(F-r)-m*m*q*q*b*d
    H=b*m**4*(r**3+F**3)+m*m*q*q*(S-s)
    return A,B,H


def inverse(front,m,F,S,C,v):
    b,r,t,s,k,_=front
    q=m-1
    d=C-k-t*(S-s)
    D=(v+m*m*F)*(v+m*F)**2
    U=m*q*b*((m+m*m)*(r+F)*v+m**3*(F*F-r*r)-m*m*q*d)
    u=U/D
    A=b+u*v/m
    return (r-v)/(q*b),-(v+F)/(q*A),u


def verify(c,t,n,m):
    R,w,P,sh,Y,p=surfaces(c,t,n,m)
    fw=prefix(c,t,n)
    b,r,T,s,k,_=fw
    assert Y[2][0]==b and Y[2][1]==b*T and p[2][0]==r
    S,C=(R.T@(w[:,None]*R))[0]
    v=p[3][0];F=-p[-1][0];q=m-1
    D=(v+m*m*F)*(v+m*F)**2
    N=m*m*q*q*(s-S)-b*((m*m+2*m)*(r+F)*v*v+(m*m+2*m**3)*(F*F-r*r)*v+m**4*(r**3+F**3))
    assert t[2]*v*D==m*N
    a,l,h=quad(fw,m,F,S,C)
    assert a*v*v+l*v+h==0
    if D and Y[3][0]:
        assert inverse(fw,m,F,S,C,v)==(c[2],c[3],t[2])
    if D and a and Y[3][0]:
        u=-l/a-v
        try:
            e,f,d=inverse(fw,m,F,S,C,u)
            R0,w0,_,_,_,p0=surfaces(c[:2]+[e,f],t[:2]+[d],n,m)
            S0,C0=(R0.T@(w0[:,None]*R0))[0]
            assert S0==S and C0==C and F==-p0[-1][0]
            return dict(original=[float(v),float(F),float(t[2])],twin=[float(u),float(e),float(f),float(d)],
                        SC=[float(S),float(C)])
        except ZeroDivisionError:pass
    return dict(momentum=float(v),power=float(F),singular_D=(not D),quadratic=(a!=0))


def run():
    rows=[]
    for k in read('runs/r3lastangle.json'):
        key=k['key'];c,t,g=data(key)
        obj=verify(list(map(Q,c)),list(map(Q,t[:3])),*map(Q,g[:,1]))
        if not rows:print(obj)
        rows.append(dict(key=key,**obj))
    rng=np.random.default_rng(628164)
    tally={}
    for i in range(900):
        c=[Q(int(k),10000)for k in rng.integers(-450,450,4)]
        t=[Q(int(k),4)for k in rng.integers(12,580,3)]
        n,m=[Q(int(k),1000)for k in rng.integers(1450,1950,2)]
        b,r,T,S,C,_=prefix(c,t,n)
        if not b:continue
        if i%6==1:c[2]=r/((m-1)*b)
        v=r-(m-1)*b*c[2];A=b+t[2]*v/m
        if not A:continue
        if i%6 in (2,3,4):
            F={2:-v/m,3:-v/(m*m),4:-r}[i%6]
            c[3]=-(v+F)/((m-1)*A)
        if i%6==5:c[0]=Q(0)
        try:result=verify(c,t,n,m)
        except ZeroDivisionError:continue
        group='regular'
        if result.get('singular_D'):group='D=0'
        elif result.get('quadratic')==False:group='r+F=0'
        elif i%6==1:group='v=0'
        tally[group]=tally.get(group,0)+1
    assert min(tally.values())>120 and len(tally)==4
    print(tally)
    Path('runs/r3rearinverse.json').write_text(json.dumps(dict(real=rows,rational=tally),indent=2)+'\n')


if __name__=='__main__':run()

