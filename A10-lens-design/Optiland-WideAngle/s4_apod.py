"""Exact F/d/C matched-index substitution and pupil transmission audit.

The judge averages *normalized* monochrome OTFs. A change of spectral
throughput uniform over the pupil therefore cancels. A nonuniform change
enters as a photon-weighted expectation over pairs of pupil points.
"""
from optical import *
from duty import pace
import itertools
table=json.loads(Path('runs/bulk_power.json').read_text())['known']
alpha=np.asarray([table.get(key,[np.nan]*3) for key in names])
def read(name):
    cfg=json.loads(Path('models/'+name+'.json').read_bytes())
    assert cfg['slot']==13 and cfg['joint'] and cfg.get('contacts',[3])==[3]
    z,I=load(name)
    assert np.isfinite(alpha[I]).all()
    return np.r_[z,cfg['efl'],cfg['fno']],I
def joint(y,I):
    s,j,R=prescription(y[:33],I,13,*y[33:35],atten=False)
    assert j==5 and abs(s[5,0]-s[6,0])<1.e-12 and s[5,1]==0.
    s[::2,5:8]=alpha[I]
    return np.delete(s,5,axis=0),j,R
keys=('clear','lowiron','green','bronze','grey')
def same_ri():
    ix=np.array([names.index('MISC:Rubin-'+k) for k in keys])
    assert np.all(G[ix]==G[ix[0]]) and np.isfinite(alpha[ix]).all()
    return ix

def basis(s,j,R,f,w,P):
    k=np.flatnonzero(s[:,3]!=1.)[[2,7]]
    ray=beam(s,j,R,f,w,P)
    depth=[]
    for a in k:
        v=s.copy();v[:,5+w]=0.
        # An auxiliary transport with unit alpha only measures path
        # length. This optical state is never ranked or exported.
        v[a,5+w]=1.
        b=beam(v,j,R,f,w,P)
        assert np.array_equal(b[:,:5],ray[:,:5])
        depth.append(np.log(b[5:,5]))
    return ray,np.stack(depth),s[k,5+w]

def trial(src,dst,N='256',slow='1'):
    import cupy as cp
    u=int(N);nu=20.
    y,I=read(src);s,j,R=joint(y,I)
    ix=same_ri();assert set(I[[2,7]]).issubset(set(ix))
    pair=np.array(list(itertools.product(ix,repeat=2)))
    n=len(pair)
    j0=np.where(np.all(pair==I[[2,7]],axis=1))[0].item()
    P,mask=pixels(u)
    xp=para(s,j)[-1]
    pts=np.vstack(([0.,0.],[0.,1.],[0.,-1.],[1.,0.],[-1.,0.],P))
    Z=np.zeros((n,4,2,3),complex)
    bulk=np.zeros((n,4,3))
    scalarcheck=0.;tic=time.monotonic()
    step=9 if u==256 else 4

    mask0=cp.asarray(mask)
    for k,f in enumerate([0.,10.,20.,30.]):
        for w in [1,0,2]:
            ray,L,orig=basis(s,j,R,f,w,pts)
            if w==1:chief=ray[0,:2]
            phase=path(ray[5:],ray[0],xp)/wl[w]
            b=cp.asarray(ray[5:,5]*np.exp(2j*np.pi*phase))
            correction=alpha[pair,w]-orig
            l=cp.asarray(L)
            def batch(A):
                # Use the same signed frequency shift and interpolation
                # as independent optical.mtf, on complex128 pupil samples.
                P=cp.zeros((len(A),u,u),dtype=cp.complex128)
                P[:,mask0]=A
                energy=cp.sum(A.real**2+A.imag**2,axis=1)
                z=[]
                for axis,du in enumerate([ray[1,3]-ray[2,3],ray[3,2]-ray[4,2]]):
                    B=P if axis==0 else cp.swapaxes(P,1,2)
                    lag=nu*wl[w]*(u-1)/abs(du)
                    assert 1.<lag<u
                    num=0.
                    for m in (int(lag),int(lag)+1):
                        num=num+(1.-abs(m-lag))*cp.sum(B[:,:-m]*cp.conj(B[:,m:]),axis=(1,2))
                    if du>0.:num=cp.conj(num)
                    z.append(num/energy*np.exp(-2j*np.pi*nu*(ray[0,1-axis]-chief[1-axis])))
                return cp.stack(z,axis=1).get(),energy.get()/A.shape[1]
            for start in range(0,n,step):
                pace(cp)
                ii=slice(start,start+step)
                a=cp.exp(cp.asarray(correction[ii])@l)*b[None,:]
                Z[ii,k,:,w],bulk[ii,k,w]=batch(a)
            vals,_=batch(cp.stack([b*.2,b*.45,b]))
            scalarcheck=max(scalarcheck,float(np.max(abs(vals-Z[j0,k,:,w]))))

    M=np.abs(Z.mean(-1));score=np.mean((1.-M)**2,axis=(1,2))
    assert scalarcheck<2.e-11
    checks=[];levels={}
    for level in [0.,.30,.35,.4,.455,.55,.61,.65]:
        ok=np.where(np.min(bulk,axis=(1,2))>=level)[0]
        if len(ok):levels[str(level)]=int(ok[score[ok].argmin()])
    test=sorted(set([j0,*levels.values()])) if int(slow)else[j0,int(score.argmin())]
    for jx in test:
        I0=I.copy();I0[[2,7]]=pair[jx]
        exact=mtf(joint(y,I0),u)
        err=abs(exact['score'][0]-score[jx])
        et=float(abs(np.array(exact['absorption_only_transmission'])-bulk[jx]).max())
        assert err<3.e-12 and et<2.e-11,(err,et)
        checks.append([int(jx),err,et])
    records=[]
    for i,(a,b) in enumerate(pair):
        rec=dict(E3=names[a],E8=names[b],score=score[i],T_min=float(bulk[i].min()),means=bulk[i].mean(0).tolist(),
                 minimum=bulk[i].min(0).tolist(),MTF=M[i].tolist())
        if i in test or names[a].endswith('grey'):print(i,rec['E3'],rec['E8'],score[i],rec['T_min'],flush=True)
        records.append(rec)
    report=dict(source=src,N=u,baseline=j0,level_winners=levels,records=records,scalar_error=scalarcheck,
           independent=checks,elapsed=time.monotonic()-tic,device=cp.cuda.runtime.getDeviceProperties(0)['name'].decode())
    Path('runs/'+dst+'_apod.json').write_text(json.dumps(report,indent=1)+'\n')
    print('validated',len(checks),'of',n,'scalar',scalarcheck,'s',report['elapsed'])


def initialize(key,dst,front='grey',rear='grey'):
    a=Path('models/'+key+'.json')
    z=json.loads(a.read_text())
    P=Path('models/'+dst+'.json');assert not P.exists()
    y,i=read(key)
    idx=same_ri()
    i0=i.copy();i0[[2,7]]=idx[[keys.index(front),keys.index(rear)]]
    assert np.array_equal(G[i0],G[i])
    s=joint(y,i)[0];s1=joint(y,i0)[0]
    assert np.array_equal(s[:,:5],s1[:,:5])
    z['ids']=[names[j]for j in i0];z['parent']=key
    for label in ('predicted','mtf','score','T_min'):z.pop(label,None)
    P.write_text(json.dumps(z,indent=2)+'\n')
    print(key,dst,z['ids'])
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])

