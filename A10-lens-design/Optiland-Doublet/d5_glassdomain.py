"""One compact envelope for every positive rear element.
A single d ray with strictly negative momentum and negative extrapolated
height bounds v on its negative half-line. Only q=m-1>0 is used.
"""
from d5_domain import *
def run(tag='d5_glassdomain',domain='d5_domain'):
    st=json.load(open('runs/'+domain+'.json'))
    f=st['key'];shape=np.load('runs/'+domain+'.npz')
    c,t,N,M,h,y=fread(f);H,u=h[1],y[1]
    Yray=on_rim(c,t,N[1],1.5,48)
    _,p,w,_,Y,*_=Yray
    Y2=w*Y
    C=p-u*Y2/H
    Ymin=Interval(min((-p/u).l,(-Y2/H).l),max((-p/u).h,(-Y2/H).h))
    assert Ymin.l>0 and C.l>=0. and p.h<0. and 0.<w.l<=w.h<1.
    # The exact-real and binary64 Abbe comparisons agree across the
    # front/rear boundary for all distinct indices except equality.
    def abbe(L):
        a,b,c=map(Q,L);return (b-1)/(a-c)
    _,idx,_=load(f);V=abbe(G[idx[0]])
    j=np.array([l for l in unique if abbe(G[l])>V],dtype=np.int32)
    assert idx[1]in j and len(np.unique(G[j],axis=0))==len(j)
    v=(G[:,1]-1)/(G[:,0]-G[:,2])
    assert set(j)==set(l for l in unique if v[l]>v[idx[0]])
    # Keep the anchor as row zero for checks throughout the tree.
    j=np.r_[np.int32(idx[1]),j[j!=idx[1]]].astype(np.int32)
    m=box(G[j,1]);q=m-1.
    assert np.min(q.l)>0. and np.min(G[j,0]-G[j,2])>0.
    # v<0 implies c>u/q; q*(u+c)/m > u.
    # delta - q >= q * |K|^2/(2m), and K_y < 0.
    L=(-p+u*Ymin/q).square()
    bound=u*Ymin/w*((1.-w)+L/(2.*m))
    assert np.min(bound.l)>0.
    raw=-2./bound
    upper=(u+1./box(99.))/q*m/u
    domain0=np.array(shape['domain'])
    dom=np.broadcast_to(domain0,(len(j),6,2)).copy()
    dom[:,3,0]=raw.l;dom[:,3,1]=upper.h
    no_neg=(u/q).l>=domain0[1,1]
    dom[no_neg,3,0]=0.
    # All elementary operations used in the anchor are identical to the
    # single-pair run, including its narrower certified ray bound.
    print("bound comparison",dom[0,3].tolist(),domain0[3].tolist(),np.min(bound.l),p.pair(),Ymin.pair(),C.pair(),flush=True)
    assert np.all(dom[0,:,0]<=domain0[:,0]) and np.all(dom[0,:,1]>=domain0[:,1])
    dom[0]=domain0
    ptr=np.broadcast_to(shape['table'],(len(j),255,2)).copy()
    ptr[:,9:12]=G[j,:,None]
    assert np.array_equal(ptr[0],shape['table'])
    np.savez_compressed('runs/'+tag+'.npz',spectrum=j,boxes=dom,table=ptr)
    info=dict(tag=tag,base=domain,input_hash=st['sha256'],sha256=hashlib.sha256(Path('runs/'+tag+'.npz').read_bytes()).hexdigest(),
              count=len(j),no_negative=int(sum(no_neg)),max_upper=float(dom[:,3,1].max()),min_lower=float(dom[:,3,0].min()),
              ray_p=p.pair(),ray_w=w.pair(),minusY=Ymin.pair(),C=C.pair(),universal_N=float(min(bound.l)),
              first=names[idx[0]],catalog_size=len(unique),glasses=[names[k]for k in j])
    print({k:v for k,v in info.items()if k!='glasses'})
    Path('runs/'+tag+'.json').write_text(json.dumps(info,indent=1)+'\n')
if __name__=='__main__':run(*sys.argv[1:])

