"""Retain a lower bound using just the pupil pairs for which the
directed spherical propagation encloses every mandatory coordinate.
Never increase a weight when dropping an uncertain collection.
"""
from d5_witness import *
def subsetcode(maxwidth=1.e10):
    s=rawsrc()
    a=s.index('    // Use the first mandatory sample')
    b=s.index('    return true;',a)
    edit=r"""
    bool seen=false;
    arc.zero();
    for(int j=t;j<3*np;j+=step){
        const double* node=pupil+6*(j%np);
        if(!off5(lens,sa,ca,j/np,iF,fmin,alpha,node,ray))continue;
        if(ray[0].b-ray[0].a>MMM||ray[1].b-ray[1].a>MMM)continue;
        if(!seen){
            X=midpoint5(ray[1]);Y=midpoint5(ray[3]);seen=true;
        }
        arc.add(node,ray,I(X),I(Y));
    }
""".replace('MMM',repr(float(maxwidth)))
    return s[:a]+edit+s[b:]
def enclose(T,cat,ids,boxes,f,n=32,lim=BORDER,width=1.e10,prev=None):
    I=cat[ids]
    if prev is None:
        flags,y=axis(T,I,f,boxes,False,lim,rawsrc())
    else:
        y=prev
        flags=np.zeros(len(ids),np.int32)
    b=flags==0
    val=y[:,3].copy()
    if np.any(b):
        flags[b],val[b]=field(T,I[b],f[b],y[b],int(n),2,1,False,lim,subsetcode(width))
    assert np.all(val[flags>=10]>lim)if np.all(flags<90)else True
    return flags,val
def exercise(tag='d5_subsetProof',src='d5_witness'):
    v=json.loads(Path('runs/'+src+'.json').read_text())
    p=Path('runs/'+src+'.npz')
    assert v['signature']==hashlib.sha256(code().encode()).hexdigest() and v['archive']==hashlib.sha256(p.read_bytes()).hexdigest()
    T,cat,idx=allrows()
    with np.load(p)as g:
        ids,br,f,y,r=[g[k]for k in ('ids','branch','interval','scale','out')]
    cfg=dict(source=src,hash=v['archive'],limit=BORDER,total=len(ids),physical=int(sum(r[:,0]!=0)),stages=[])
    d=0
    for n,width in [(8,1.e10),(32,.5),(128,.5),(256,.05),(1024,.01)]:
        flags,vals=enclose(T,cat,ids,y,f,n,BORDER,width)
        mask=(flags==0)|(flags>=90)
        success=(flags>=10)&(flags<90)
        low=float(vals[success].min())if np.any(success)else None
        cfg['stages'].append(dict(n=n,width=width,fraction=len(ids),hist=hist(flags),minimum=low,
            remains=int(sum(mask)),unresolved=int(sum(mask&(r[:,0]==0))),code=hashlib.sha256(subsetcode(width).encode()).hexdigest()))
        print(n,len(ids),hist(flags),low,sum(mask),sum(mask&(r[:,0]==0)),flush=True)
        if not np.any(mask):break
        ids,br,f,y,r=[a[mask]for a in [ids,br,f,y,r]]
        d+=1
    Path('runs/'+tag+'.json').write_text(json.dumps(cfg,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
