"""Resolve surviving cubic scale--coma roots via exact binary rationals,
full real-ray Taylor enclosures and independent high precision end points.
"""
from d5_sagfield import *
import d5_scalecheck as sc
import d5_endpoint as ep
import d5_sagexact as rational
from d5_scale import use_with
from d5_scalecheck import Rat
from fractions import Fraction as Q
def isolate_shape(params,indices,f=101,off=0.,raw=False):
    T,box=params
    R,H,la,W,Sstar,Jstar=map(Q,T[:6]);n,m=map(Q,G[indices,1])
    B,b,Z,v,S0,J0=rational.small(R,H,la,W,n,m)
    def val(C):
        z=C*Z
        return C**3*(v*S0-Z*J0)+(m+z)*(m*m+z)*(1+z)/(m*(m-1)**2)-v*Sstar+z*Jstar
    low,high=map(Q,box)
    assert 0<low<high and val(low)*val(high)<0
    neg=val(low)<0
    for j in range(190):
        mid=(low+high)/2;v0=val(mid)
        if not v0:low=high=mid;break
        if (v0<0)==neg:low=mid
        else:high=mid
    C=Rat(low,high);z=C*Z
    L=(m+z)*(m*m+z)/(m*m*(m-1)**2)
    h=L*(m+z)-z*z*z/(m*m)
    g=-1-(1+z)*(m+z)/(m*(m-1))
    den=C*(m+z)*L
    if abs(v)>=abs(Z):k=(C*Jstar-C*C*C*J0-h*b-C*g)/(den*v)
    else:k=(Sstar-C*C*C*S0-h*B)/(den*Z)
    A=B+k*z
    assert k.l>0 and A.l*A.r>0
    c4=-(1+z)/((m-1)*A)
    for test in (C*C*C*S0+h*B+den*Z*k-Sstar,C*C*C*J0+h*b+C*g+den*v*k-C*Jstar):
        assert test.l<=0<=test.r
    lens=[C*R/f,C/f,C*la/f,c4/f,H*f/C,W*f/C,m*k*f,A*f+Q(off)]
    gap=[str(low),str(high)]
    if raw:return lens,gap
    return np.array([u.out()for u in lens]),gap
def run(tag='d5_sagEnd',src='d5_sagField',pieces='1',refine='128',prec='176',cap='64'):
    d,T,cat,ids,branch,I,f,y=report(src)
    use=np.unique(np.column_stack((ids,branch)),axis=0,return_index=True)[1]
    assert len(use)<=int(cap)
    tool=use_with(sc.tools,dict(isolate=isolate_shape))
    test=use_with(sc.certify,dict(tools=tool))
    arb=use_with(ep.at,dict(isolate=isolate_shape))
    ep.c.ctx.prec=int(prec)
    t=time.monotonic()
    cfg=dict(source=src,source_digest=d['archive'],target=T.tolist(),anchor=d['anchor'],limit=d['limit'],
      pairs=len(use),precision=int(prec),observations=9216,signature=hashlib.sha256(Path('d5_cartesian.py').read_bytes()).hexdigest(),
      timecode=hashlib.sha256(Path('d5_sagend.py').read_bytes()).hexdigest(),results=[])
    for k in use:
        sel=(ids==ids[k])&(branch==branch[k])
        box=y[k,:2]
        assert np.all(y[sel,:2]==box)
        param=(T,box)
        row=test(param,I[k],int(pieces),int(refine),101)
        row.update(id=int(ids[k]),branch=int(branch[k]),scale=box.tolist())
        if row['status']=='ok'and row['decreasing']:
            v,df,sensor,root=arb(param,I[k])
            assert row['gap']==root
            l,h=row['ends'][0]['score']
            inside=ep.c.ar(l)<v<ep.c.ar(h)
            assert inside
            row['endpoint']=dict(score=str(v),enclosure=ep.c.encl(v),df=ep.c.encl(df),
                sensor=ep.c.encl(sensor),checked=bool(inside),higher=bool(v>ep.c.ar(Q('0.00430057285'))))
            print('endpoint',row['id'],row['branch'],v,flush=True)
        cfg['results'].append(row)
        cfg['complete']=len(cfg['results'])==len(use)
        cfg['all_above']=cfg['complete']and all(x.get('clears',False)for x in cfg['results'])
        cfg['elapsed']=time.monotonic()-t
        Path('runs/'+tag+'.json').write_text(json.dumps(cfg,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])
