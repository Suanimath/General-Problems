"""Use the exact F-C focus identity and the axial cubic condition.
When the correction to the secant equation is supplied, total degree two
is enough even though the rear faces have arbitrary thickness.
"""
from r3_rear_inverse import *
from r3_affine import gauss


def colorquad(front,m,F,S,E):
    b,r,t,s,k,_=front;q=m-1
    # m^2 q^2(s-S) + b (v-m^2 r)(mr-v)^2 - b D(v)
    k=m*q*b*b*E
    A=-b*(m*m+2*m)*(r+F)-k
    B=b*(m*m+2*m**3)*(r*r-F*F)-k*(m+m*m)*F
    H=m*m*q*q*(s-S)-b*m**4*(r**3+F**3)-k*m**3*F*F
    return A,B,H


def coefficients(c,t,n,m):
    q=[gauss(c,t,(a,b))for a,b in zip(n,m)]
    b,R,d,E=[list(t)for t in zip(*q)]
    v=m[1]*d[1]*b[1];f=b[1]*E[1]
    A0=(R[1]+E[1])/(m[1]-1)
    e=(R[0]-R[2])/(m[0]-m[2])-A0
    diff=(d[0]+d[2]-2*d[1])*(A0-(R[1]+c[2])/m[1])-(d[0]-d[1])*(d[2]-d[1])*(1+t[2]*c[3])
    fc=(1+t[2]*d[0])/E[0]-(1+t[2]*d[2])/E[2]
    target=e-diff*t[2]-fc*E[0]*E[2]/(m[0]-m[2])
    assert target==t[2]*v*(v+m[1]*f)/(m[1]**2*(m[1]-1)*b[1]**2)
    return target,e,fc,diff


def check(c,t,n,m):
    target,e,fc,diff=coefficients(c,t,n,m)
    INC,w,_,_,_,p=surfaces(c,t,n[1],m[1])
    v=p[3][0];F=-p[4][0]
    S,C=(INC.T@(w[:,None]*INC))[0]
    fixed=prefix(c,t,n[1])
    a,b,r=colorquad(fixed,m[1],F,S,target)
    assert a*v*v+b*v+r==0
    return dict(momentum=float(v),focus_diff=float(fc),target=float(target),uncorrected=float(e),
        v2a=float(a),spectrum_correction=float(diff*t[2]),SC=[float(S),float(C)])


def run():
    data0=[]
    for k in read('runs/r3lastangle.json'):
        name=k['key'];c,t,g=data(name)
        o=check(list(map(Q,c)),list(map(Q,t[:3])),*map(lambda v:list(map(Q,v)),g))
        data0.append(dict(key=name,**o))
    nvalid=0
    rng=np.random.default_rng(94105)
    for j in range(600):
        i=rng.choice(unique,2,replace=False)
        n,m=[list(map(Q,v))for v in G[i]]
        c=[Q(int(r),10000)for r in rng.integers(-600,600,4)]
        t=[Q(int(r),8)for r in rng.integers(17,2000,3)]
        if j%5==1:c[3]=Q(0)
        if j%5==2:
            b,r,*_=prefix(c,t,n[1]);c[2]=r/((m[1]-1)*b)
        check(c,t,n,m)
        nvalid+=1
    print('rational',nvalid,'real',len(data0),'first',data0[0])
    Path('runs/r3rearcolor.json').write_text(json.dumps(dict(count=nvalid,experiments=data0),indent=2)+'\n')


if __name__=='__main__':run()

