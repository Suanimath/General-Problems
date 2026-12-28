"""Save and verify the best returned designs by glass order and entrance
stop. The optimization has ended on the GPU. No post-hoc CPU optimization.
"""
from r3_compare import *


def sign(z,p):
    n,m=G[p,1]
    f=100.+z[8];c=z[:3]*f/100.
    x=(1.-n)*c[0]
    a=1.+x*z[3]*10./(f*n)
    y=x+(n-1.)*a*c[1]
    b=a+y*z[4]*10./f
    u=y-(m-1.)*b*c[2]
    v=np.array([x/n**2,y-x/n**2,u/m**2-y,-1.-u/m**2])
    return ''.join('+'if a>0. else '-'for a in v)


def certify(label,z,p,s,f=None):
    z=z.copy()
    if f is not None:z[8]=f-100.
    r,v,info=measure(z,p,int(s),5,0.)
    res=dict(key=label,glass=[names[j]for j in p],slot=int(s),rms_um=float(r),native_violation=float(v),
           signature=sign(z,p),reference_f=f)
    save(label,z,p,int(s),5,0.)
    export(label)
    report=json.loads(Path('models/'+label+'.report.json').read_text())
    assert report['official']
    res.update(eligible=report['eligible'],violations=report['violations'],score=report['score'])
    if report['eligible']:
        audit(label)
        q=json.loads(Path('runs/independent_'+label+'.json').read_text())
        res.update(independent=q['independent_score'],delta=q['delta'],EPD=q['EPD_mm'],EFL=q['EFL_mm'])
        assert abs(q['EPD_mm']-12.5)<1.e-9 and abs(q['delta'])<1.e-8
    return res


def run(tag,name):
    d=np.load('models/'+tag+'.npz')
    z,i,s,c=map(d.__getitem__,('z','i','s','c'))
    reverse=(V[i[:,0]]>V[i[:,1]])
    records=[]
    for a in (0,1):
        for slot in np.unique(s[reverse==a]):
            ids=np.flatnonzero((reverse==a)&(s==slot));k=ids[np.argmin(c[ids])]
            key=name+str(a)+'stop'+str(slot)
            res=certify(key,z[k],i[k],s[k],100.999997)
            records.append(dict(rank=int(k),proxy_um=c[k],same_order_and_stop=len(ids),**res))
    Path('runs/'+tag+'_locked.json').write_text(json.dumps(records,indent=2)+'\n')
    for r in records:print(r['key'],r['signature'],r['score'],r['eligible'])


if __name__=='__main__':run(*sys.argv[1:])
