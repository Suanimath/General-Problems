"""Vector Zernike expansion of a centred polychromatic geometric ray spot.
The truncated orthonormal expansion gives a lower bound at a fixed prescription.
It is a discrete projection, not a Seidel or wave-aberration series.
"""
from d5_modes import *
from scipy.special import eval_jacobi
@lru_cache(None)
def basis(n,m,degree=7,order=9):
    # Positive polar angle runs from y towards x, signed spin is essential.
    B=nodes(n,m)
    x,y,w=B.T
    a=y+1j*x
    rr=2.*(x*x+y*y)-1.
    u=np.sin(np.array([0.,1.5,3.])*np.pi/180.)
    u=u/u[-1]
    assert degree<m and degree<2*n
    colors=np.array([[1,1,1],[1,0,-1],[1,-2,1]],float)
    colors/=np.linalg.norm(colors,axis=1)[:,None]
    labels=[];rows=[]
    for j in range(degree+1):
        for l in range(-j,j+1,2):
            d=abs(1-l)
            if j+d>order:continue
            radial=np.sqrt((j+1)*w)*eval_jacobi((j-abs(l))//2,0,abs(l),rr)
            q=radial*(a**l if l>=0 else a.conjugate()**(-l))
            angle=np.stack((q.imag,q.real),axis=-1)
            field=[]
            for h in range(d,min(d+2*(2+(l==1)),order-j+1),2):
                v=u**h
                for z in field:v=v-z*(z@v)
                v/=np.linalg.norm(v)
                field.append(v)
                for c,z in enumerate(colors):
                    labels.append((j,l,h,c))
                    rows.append(np.einsum('i,j,ak->ijak',v,z,angle).ravel())
    H=np.array(rows)
    assert np.max(abs(H@H.T-np.eye(len(H))))<5.e-12
    return H,labels

def decompose(v,n,m,degree,order,mode='perp'):
    H,labels=basis(n,m,degree,order)
    t=base(n,m)[0]
    ref=v.copy()
    if mode=='perp':v=v-t[:6].T@(t[:6]@v)
    if mode=='rest':v=v-t.T@(t@v)
    e=H@v
    tail=v-H.T@e
    assert abs(tail@tail+e@e-v@v)<1.e-12
    total=float(v@v);r=float(tail@tail)
    p=e**2
    energy={};names=['mean','FC','second']
    for tag,idx in [('color',3),('radial',0),('spin',1),('field',2),('order',None)]:
        val=[l[idx] if idx is not None else l[0]+l[2]for l in labels]
        energy[tag]={str(k) if idx!=3 else names[k]:float(p[np.array(val)==k].sum()) for k in sorted(set(val))}
    top=[dict(idx=int(k),mode=labels[k],a=float(e[k]),power=float(p[k]))for k in p.argsort()[::-1][:20]]
    return dict(initial=float(ref@ref),total=total,tail=r,energy=energy,largest=top,coeff=e.tolist())
def main(tag='d5_resolve',src='d5_caustic'):
    data=json.load(open('runs/'+src+'.json'))[-1]
    ref,i,s=load(data['key'])
    out=[]
    for n,m in [(8,16),(16,32),(32,64)]:
        labels=basis(n,m)[1]
        w={}
        for a in ['reference','near','fold','far','same_six']:
            z=ref if a=='reference' else np.array(data[a]['z'])
            r,g,diag=trace(z,i,s,n,m,fixed=True)
            w[a]={mode:decompose(r,n,m,7,9,mode)for mode in ('full','perp','rest')}
            v=w[a]['perp']
            if n==16:print(a,np.round(np.array(list(v['energy']['color'].values()))*1.e6,2),round(v['tail']*1.e6,3),
                         [(x['mode'],round(x['a']*1000,3))for x in v['largest'][:5]])
        out.append(dict(n=n,m=m,labels=labels,records=w))
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':main(*sys.argv[1:])
