"""Turn a local score certificate into one valid on the entire sensor line.

Optical geometry and focal length are held fixed when shifting the common
sensor. The shift is an exact scalar projection of every centred ray.
"""
from r3_oct_proof import *


def source(k):
    s,labels=source8(k)
    for a,b in [
        ('struct XY {J x,y;};','struct XY {J x,y,u,v;};'),
        ('return {X,Y};','return {X,Y,l/w,m/w};'),
        ('J score(0.);','J nom(0.),den(0.);'),
        ('J cx(0.),cy(0.);','J cx(0.),cy(0.),cu(0.),cv(0.);'),
        ('cy=cy+I(t[2])*v.y;', 'cy=cy+I(t[2])*v.y;cu=cu+I(t[2])*v.u;cv=cv+I(t[2])*v.v;'),
        ('cy=cy*inv(I(3.));','cy=cy*inv(I(3.));cu=cu*inv(I(3.));cv=cv*inv(I(3.));'),
        ('score=score+I(nodes[3*p+2])*(x*x+y*y);',
         '''J a=v.u-cu,b=v.v-cv;
                nom=nom+I(nodes[3*p+2])*(x*a+y*b);
                den=den+I(nodes[3*p+2])*(a*a+b*b);'''),
        ('score=score*(I(2500.)/I(9.));',
         'if(!(den.span().a>0.))throw Invalid{};J score=(J(0.)-nom)/den;'),
        ('result[pos++]=score.err;', 'result[pos++]=score.err;put(den.span());')]:
        assert s.count(a)==1,a
        s=s.replace(a,b)
    return s,labels


def evaluate(k,x,g,B,extent,ang,nodes):
    src,labels=source(k)
    with tempfile.TemporaryDirectory() as td:
        name=Path(td)/'model.so'
        subprocess.run(['g++','-std=c++17','-fPIC','-O3','-ffp-contract=off','-fno-fast-math','-shared',
             '-x','c++','-','-o',str(name)],input=src.encode(),check=True)
        lib=ct.CDLL(str(name))
        lib.certify.argtypes=[ct.c_void_p]*6+[ct.c_int,ct.c_void_p]
        lib.certify.restype=ct.c_int
        arr=[x,g,B,extent,ang,nodes]
        assert all(a.flags.c_contiguous and a.dtype==np.float64 for a in arr)
        out=np.zeros(2*len(labels)+3)
        ret=lib.certify(*[a.ctypes.data for a in arr],len(nodes),out.ctypes.data)
        assert ret==len(out) and np.isfinite(out).all() and out[-3]>=0. and out[-1]>=out[-2]>0.
    return dict(source=sha256(src.encode()).hexdigest(),terms=labels,
        coefficients=out[:-3].reshape(-1,2).tolist(),tail=out[-3],denominator=out[-2:].tolist())


def verify(d):
    tag=d['target']
    args=proof_inputs(tag)
    cert=read('runs/'+tag+'_proof.json')
    assert cert==bound(args,*map(Q,cert['alpha']))
    spec=args[1]
    assert d['frame']==spec['frame'] and d['target_file']==args[6]
    assert d['order']>=1 and d['tail']>=0 and d['denominator'][0]>0.
    s,labels=source(d['order']);assert d['source']==sha256(s.encode()).hexdigest()
    assert list(map(tuple,d['terms']))==labels and len(labels)==len(d['coefficients'])
    B=d['frame'];raw=list(map(Q,d['extent']))
    assert all(x>0 for x in raw)
    sizes=[Q(x)*Q(cert['alpha'][int(j==7)])for j,x in enumerate(spec['extent'])]
    e=[Q(j==6) for j in range(8)]
    # One millimetre of additional sensor displacement, no other change.
    v=rational_solve(B,e)
    assert [dot(map(Q,t),v)for t in B]==e and v[-1]==0
    H=[bounds(t)for t in d['coefficients']]
    def rad(t):return max(-t[0],t[1])
    higher=[Q(0)]*(d['order']+2)
    for p,q in zip(labels,H):
        if sum(p)!=1:higher[sum(p)]+=rad(q)
    higher[-1]=Q(d['tail'])
    rows=[]
    for j,a in enumerate(v):
        u=Q(0)
        for i,h in enumerate(H[1:9]):
            assert labels[1+i][i]==1
            u+=max(abs(a*z+(i==j)*raw[i])for z in h)
        rows.append(u)
    def assess(r):
        assert 0<=r<=1
        rem=sum(x*r**i for i,x in enumerate(higher))
        return [r*u+abs(a)*rem for u,a in zip(rows,v)]
    def ok(r):return all(a<=b for a,b in zip(assess(r),sizes))
    i,j=0,100001
    while j>i+1:
        m=(i+j)//2
        if ok(Q(m,100000)):i=m
        else:j=m
    assert i>0
    r=Q(i,100000)
    u=assess(r)
    assert ok(r)
    req=proof_inputs('r3oct4t')[1]
    assert req['frame']==B and list(map(Q,read('runs/r3oct4t_proof.json')['alpha']))==[1,1]
    ratio=min(a*r/Q(b)for a,b in zip(raw,req['extent']))
    return dict(shift_direction=list(map(str,v)),linear_abs_upper=list(map(hi,rows)),
        higher_abs_upper=list(map(hi,higher)),factor=str(r),compared_to_smaller_box_lower=lo(ratio),
        supported_extent_lower=[lo(z*r)for z in raw],mapped_upper=list(map(hi,u)),target_lower=list(map(lo,sizes)),
        max_ratio=hi(max(a/b for a,b in zip(u,sizes))),upper_remaining_gain=cert['upper_remaining_gain'])


def run(file='r3sensor3',order='3',extent='r3oct4w',target='r3oct4w'):
    t0=time.monotonic()
    pr=proof_inputs(target)
    dx=proof_inputs(extent)[1];B=np.array(dx['frame'])
    x,g,_,ang,nodes=source_data()
    d=evaluate(int(order),x,g,B,np.array(dx['extent']),ang,nodes)
    d.update(order=int(order),frame=B.tolist(),extent=dx['extent'],target=target,
        target_file=pr[6],rays=len(nodes)*9)
    rec=verify(d)
    print(file,'tail',d['tail'],'den',d['denominator'],'factor',rec['factor'],
          'ratio',rec['compared_to_smaller_box_lower'],'seconds',time.monotonic()-t0)
    print('bounds',rec['mapped_upper'])
    f=Path('runs/'+file+'.json')
    assert not f.exists()
    f.write_text(json.dumps(dict(model=d,result=rec),indent=2,allow_nan=False)+'\n')
    inp=read(f)
    assert verify(inp['model'])==inp['result']


if __name__=='__main__':run(*sys.argv[1:])

