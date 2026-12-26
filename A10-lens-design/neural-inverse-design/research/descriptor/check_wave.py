"""DG19 diagnostic validation. Do not treat individual wavelengths as incoherent MTF scalars."""
from wave_dg import *
def test_pair(z,h,k):
    a=driver(z,h,k,20.)
    p,w=disk(6,18);p=p.copy()
    x=scan(a,p)
    y=pairs(a,p,x,[0.,0.])
    zero=np.max(abs(y[:,:2]-np.array([[0.,1.]])))
    ds=np.array([.03,.012])
    t=pairs(a,p,x,ds)
    active=t[:,1]>0
    fd=[]
    for j in range(2):
        d=np.zeros(2);d[j]=1.e-5
        D=(scan(a,p+d)-scan(a,p-d))/(2.e-5)
        fd.append(max(abs((D[:,2:4]-x[:,6+j:10:2]).ravel())))
    r=p.copy()
    for _ in range(6):
        b=scan(a,r)
        v=ds+x[:,2:4]-b[:,2:4]
        E=b[:,6:10].reshape(-1,2,2)
        d=np.linalg.solve(E,v[:,:,None])[:,:,0]
        r[active]+=d[active]
    b=scan(a,r)
    err=max(abs((x[:,2:4]+ds-b[:,2:4])[active].ravel()))
    phase=max(abs(b[active,4]-x[active,4]-t[active,0]))
    jac=max(abs(np.sqrt(x[active,12]/b[active,12])-t[active,1]))
    require(max(zero,err,phase,jac,*fd)<1.e-8,'wave inversion')
    return dict(max_fd=max(fd),identity=zero,inverse=err,phase=phase,weight=jac)
def one(exp,i,guard):
    sample=DATA/'DG19';coarse=read(sample/f'{exp}_{i}_r32_104.json')
    v=read(DATA/exp/'candidates.json')[f'trial_{i}']
    z,g=point(v)
    q=read(sample/f'{exp}_{i}_r64_224.json')
    test=[test_pair(z,h,k) for h in (0.,14.) for k in range(3)]
    a=DATA/'DG07/optiland'/f'{exp}_trial_{i}.json' if exp=='DG06' else DATA/exp/'optiland'/f'trial_{i}.json'
    v=read(a)
    opt=np.array([item['ts'] for item in v['mtf'] if item['sampling']==160])
    ray=np.stack([r['mono'] for r in q['data']])[...,0].transpose(1,0,2)
    # Optiland is tangential, sagittal. For a +y field our two axes are x, y.
    opt=opt[:,:,::-1,[2,4]].transpose(0,1,3,2).reshape(3,3,4)
    diff=np.array([r['mtf'] for r in q['data']])-np.array([r['mtf'] for r in coarse['data']])
    return dict(max_mtf_change=np.max(abs(diff),axis=(0,1)),against_fft=np.max(abs(opt-ray),axis=(0,1)),
                optiland=opt,ours=ray,numerical=test,raw_identities=np.stack([r['checksums'] for r in q['data']]))
def run():
    sample=DATA/'DG19';guard=Guard(sample)
    src=[('DG06',35),('DG14',0),('DG14',34)]
    assess(sample,src,[(64,224)],np.array([0.,9.8,14.]),guard)
    for j,(exp,i) in enumerate(src):
        r=one(exp,i,guard);save(sample/f'check_{exp}_{i}.json',r)
        print(exp,i,r['max_mtf_change'],r['against_fft'])
        guard.tick(j+1,len(src))
if __name__=='__main__':run()
