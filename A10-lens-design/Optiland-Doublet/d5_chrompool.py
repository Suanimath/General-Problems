"""Frozen physical-glass BPH pool. Different stops and orders share
identical origins. Reversal swaps A and D, leaving d-line EFL fixed.
The stop diameter and common detector are re-evaluated after reversal.
"""
from d5_colour import *
from d5_bph import pair
def reverse(z,i):
    n,m=G[i,1];x,y,r=z[:3]*.01;t,g,u=z[3:6]*10.
    b=1.-(n-1.)*x*t/n;P=-(n-1.)*x+(n-1.)*y*b
    R=b+g*P;U=P-(m-1.)*r*R;A=R+u*U/m
    if abs(A)<1.e-7:return
    c=(U+1./(100.+z[8]))/((1.-m)*A)
    w=z.copy();w[:3]=-100.*np.array([c,r,y]);w[3:6]=z[3:6][::-1]
    w[7]=1.-w[7];w[6]=0.
    return w

def seed(tag='d5_BPHpool'):
    y,J,_=pair()
    t=Path('models/'+tag+'.npz')
    assert not t.exists()
    src=Path('models/d5gc_bphA.npz')
    d=np.load(src);assert (d['I']==J).all()
    rng=np.random.default_rng(27182818)
    base=[(q,0,j)for j,q in enumerate(d['z'])]
    source=['quintic'];hashes=[hashlib.sha256(src.read_bytes()).hexdigest()]
    for key in ['d5_sagAll','d5_angleG','d5_coneA','d5_stripA','d5_twins','d5_sagtwin','d4TX0']:
        a=Path('models/'+key+'.npz')
        if not a.exists():continue
        D=np.load(a)
        if 'z'not in D.files or D['z'].ndim!=2 or D['z'].shape[1]!=9:continue
        h=D['z']
        samples=rng.choice(len(h),min(480,len(h)),replace=False)
        source.append(key);hashes.append(hashlib.sha256(a.read_bytes()).hexdigest())
        for j in samples:
            z=h[j].copy()
            if not np.isfinite(z).all() or min(z[3:6])<0.:continue
            z[6]=0.;z[7]=min(.99,max(.01,z[7]));z[8]=min(.99999,max(-.99999,z[8]))
            base.append((z,len(source)-1,int(j)))
    # The negative entrance example is legal only with an internal
    # or curved stop. Test a shape family, including magnification A>1.
    src_len=len(source)
    for j in range(768):
        z=np.array([-.5,4.2,4.5,3.,.4,2.5,0.,.5,.99999])
        z[:6]*=np.exp(rng.normal(size=6)*[.55,.21,.19,.52,.75,.4])
        z[7]=rng.uniform(.04,.96);base.append((z,src_len,j))
    source.append('expansion')
    groups={};raw=[];slots=[10,0,1,2,3,4,11]
    for rev in range(2):
        i=J[::-1].copy() if rev else J.copy()
        for zz,src_idx,j in base:
            z=reverse(zz,J)if rev else zz.copy()
            if z is None:continue
            for slot in slots:
                if slot==10 and z[0]<0.:continue
                if slot==4:z[7]=min(.96,max(.04,z[7]))
                try:r,g,b=trace(z,i,slot,2,3,amin=.4)
                except ArithmeticError:continue
                score=r@r+.1*np.square(np.minimum(g,0.)).sum()
                if not np.isfinite(score)or score>=1.e5:continue
                row=(z.copy(),i.copy(),slot,src_idx,j,b[16],score,r@r,min(g))
                raw.append(row)
                group=(rev,slot,0 if src_idx==0 else 1 if b[16]<1. else 2)
                groups.setdefault(group,[]).append(len(raw)-1)
    # Prefer optically sensible starts but keep representatives from
    # every source and each sign of d-line magnification minus one.
    out=[];stats=[]
    for l,key in enumerate(sorted(groups)):
        a=np.array(sorted(groups[key],key=lambda k:raw[k][6]))
        cap=96 if key[2]else (320 if key[1]==10 else 52)
        seen=set();take=[]
        for pos in a:
            z,i,s,k,j,A,*_=raw[pos]
            code=(tuple(np.round(z[:6],6)),round(z[7],5)if s==4 else 0)
            if code in seen:continue
            seen.add(code);take.append(pos)
        p=np.array(take)
        if len(p)>cap:
            h=cap//2;idx=[*p[:h]];extra=p[h:]
            labels=np.array([raw[k][3] for k in extra])
            c=np.bincount(labels)
            w=1./c[labels]
            idx+=list(rng.choice(extra,cap-h,replace=False,p=w/w.sum()));p=np.array(idx)
        for k in p:out.append((*raw[k],l))
        stats.append(dict(group=l,which=list(key),traced=len(a),unique=len(take),retained=len(p)))
    v=list(map(np.array,zip(*out)))
    z,I,s,origin,j,A,r,b,g,group=v
    assert np.all(np.isin(s,slots))and len(z)>300
    np.savez_compressed(t,z=z,I=I,s=s,origin=origin,row=j,A=A,proxy=r,raw=b,slack=g,group=group)
    q=dict(anchors=len(base),records=len(z),sources=source,digests=hashes,stops=slots,
           reversed=int(np.sum(I[:,0]!=J[0])),above_unit=int((A>1).sum()),groups=stats)
    print('BPH pool',q['records'],q['reversed'],q['above_unit'],source,flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(q,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

