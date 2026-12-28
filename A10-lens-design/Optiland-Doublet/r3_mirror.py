"""Group equivalent directions, enclose each actual rounded pupil point.

For zero field use one radial ray per ring. For a nonzero field each
ray and its x-reflection are represented by a box containing both.
The score is still evaluated on the original weights of all 1,024 rays.
"""
from r3_tma import *
from fractions import Fraction


@lru_cache(None)
def tables():
    nodes,_,ang=pupil();x,y,w=nodes.T
    t=iv.box(x).square()+iv.box(y).square()
    r=t.root()
    p=iv.box(x)/r;q=iv.box(y)/r
    rx=iv.box(abs(x))*6.25;ry=iv.box(y)*6.25
    r=r*6.25
    direction=np.column_stack((p.l,p.h,q.l,q.h))
    assert (r.l>0.).all()
    # Construct the partition using the actual samples, without assuming
    # that sin(pi) or cos(pi/2) are exactly zero in binary64.
    angle=np.rint((np.arctan2(y,abs(x))+np.pi/2)*(32./np.pi)).astype(np.int32)
    assert angle.min()==0 and angle.max()==32
    ids=33*(np.arange(1024)//64)+angle
    mult=np.bincount(ids).reshape((16,33))
    assert (mult[:,[0,-1]]==1).all() and (mult[:,1:-1]==2).all()
    pad=np.zeros((16+2*16*33,5),float)
    for i in range(16):
        sl=slice(64*i,64*i+64)
        pad[i,:2]=np.min(r.l[sl]),np.max(r.h[sl])
    for i in range(528):
        rows=np.flatnonzero(ids==i)
        a,b,c,d=rx.l[rows].min(),rx.h[rows].max(),ry.l[rows].min(),ry.h[rows].max()
        assert b-a<1.e-12 and d-c<1.e-12
        for m in (0,1):pad[16+m*528+i]=a,b,c,d,m+1
    perm=np.column_stack((ids,(x<0).astype(np.int32))).astype(np.int32)
    return np.ascontiguousarray(pad),np.ascontiguousarray(perm),np.ascontiguousarray(direction)


def check():
    v,k,d=tables()
    nodes,_,angle=pupil()
    assert angle[0,0,0]<=0.<=angle[0,0,1]and angle[0,1,0]<=1.<=angle[0,1,1]
    for z,(x,y,w)in enumerate(nodes):
        a,b=map(Q,v[z//64,:2])
        r=Q(x)**2+Q(y)**2
        assert a*a<=Q(25,4)**2*r<=b*b
        for p,l,h in ((x,*d[z,:2]),(y,*d[z,2:])):
            u,n=(Q(l),Q(h))if p>=0 else(-Q(h),-Q(l))
            assert n>=0. and (u<=0. or u*u*r<=Q(p)**2)and n*n*r>=Q(p)**2
        for i in range(2):
            A,B,C,D,f=map(Q,v[16+i*528+k[z,0]])
            assert A<=abs(Q(x))*Q(25,4)<=B and C<=Q(y)*Q(25,4)<=D and f==i+1
            assert k[z,1]==int(x<0.)
    return dict(models=3*len(v),rays=9*len(nodes),checks=len(k),
                 tables=[digest(t.tobytes())for t in (v,k,d)])


def folded(y,frame,glass,ang):
    # Compare to direct dense host models, using their centre and slopes
    # and rotating a separate, radial, bound for the axial remainder.
    u=y.copy()
    pad,_,d=tables()
    p=np.zeros((16,3))
    p[:,0]=.5*(pad[:16,0]+pad[:16,1])/6.25
    radial=affine(frame,glass,p,ang)[0,:,:,0,18]
    for col in (0,1):
        v=np.max(abs(d[:,col*2:col*2+2]),axis=1)
        u[0,:,:,col,18]=np.repeat(radial,64,axis=1)*v[None,:]
    return u


def verify(tag='r3mirror'):
    c=check()
    print(c)
    Path('runs/'+tag+'.json').write_text(json.dumps(c,indent=2)+'\n')


if __name__=='__main__':verify(*sys.argv[1:])

