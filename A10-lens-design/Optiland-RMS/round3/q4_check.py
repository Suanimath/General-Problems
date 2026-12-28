"""Brute force checks for the full six-glass, switching-inequality Schur sieve."""
from q4_pivot import *
def one(tag,rm=1.8,rz=4.,rms=.24):
    a=dict(np.load('models/'+tag+'.npz'))
    cat=np.unique(a['i'])
    I0=np.array(list(itertools.product(cat,repeat=6)))
    take=np.linalg.norm((h[I0]-h[a['i']]).reshape(len(I0),-1),axis=1)<=rm+1.e-12
    I=I0[take]
    t=qp(a,I,rm,rz,rms)
    r=(t['upper']<=rms**2+1.e-7)&(t['slack'].min(1)>=-1e-7)
    expect=set(map(tuple,I[r]))
    print('brute',tag,len(I0),len(I),len(expect),'min',t['lower'].min(),t['upper'].min(),'slack',t['slack'][r].min())
    assert tuple(a['i'])in expect
    for order in ((0,2,1,5,4,3),(3,4,1,2,0,5),(1,5,4,0,3,2)):
        out,doc=scan(a,order,rm,rz,rms,cat=cat,style=3)
        got=set(map(tuple,out))
        assert doc['complete']and expect.issubset(got),(len(expect),len(got),len(expect-got))
        s=qp(a,out,rm,rz,rms)
        good=(s['upper']<=rms**2+1.e-7)&(s['slack'].min(1)>=-1e-7)
        assert set(map(tuple,out[good]))==expect
        print('order',order,len(got),len(expect),doc['complete'])
    print('ok')
if __name__=='__main__':
    for tag in sys.argv[1:]:one(tag)
