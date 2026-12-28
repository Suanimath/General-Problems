"""Exact nonnegative split of 1 - |polychromatic OTF| on a sampled disk.

The lost overlap equals the sum of the unpaired endpoint energy and the
squared change of amplitude inside the overlap. The remaining loss is the
phase mismatch after a common complex rotation, including spectral shifts.
No extra ray, field, wavelength or frequency is added to this identity.
"""
from optical import *
from audit import fixed
from x4path import alpha,grey

def terms(pupil,mask,axis,lag):
    if axis:pupil,mask=pupil.T,mask.T
    E=np.sum(abs(pupil)**2)
    def at(k):
        if k==0:return np.array([1.,0.,0.,0.])
        L=pupil[:-k];R=pupil[k:]
        valid=mask[:-k]&mask[k:]
        p=L[valid];q=R[valid]
        amplitude=abs(p);shifted=abs(q)
        edge=1.-.5*(amplitude@amplitude+shifted@shifted)/E
        mismatch=.5*np.sum((amplitude-shifted)**2)/E
        complex_otf=np.vdot(q,p)/E
        assert abs(1.-edge-mismatch-amplitude@shifted/E)<1.e-12
        return np.array([complex_otf.real,complex_otf.imag,edge,mismatch])
    k=int(lag);t=lag-k
    return (1.-t)*at(k)+t*at(k+1)

def split(args,N=256):
    s,j,R=args;xp=para(s,j)[-1]
    pts,mask=pixels(N)
    P=np.vstack(([[0.,0.],[0.,1.],[0.,-1.],[1.,0.],[-1.,0.]],pts))
    bundle=np.empty((4,2,3,4))
    for m,f in enumerate((0.,10.,20.,30.)):
        for w in (1,0,2):
            r=beam(s,j,R,f,w,P)
            if w==1:chief=r[0,:2]
            wave=np.zeros(mask.shape,complex)
            wave[mask]=r[5:,5]*np.exp(2j*np.pi*path(r[5:],r[0],xp)/wl[w])
            for a,du in enumerate((r[1,3]-r[2,3],r[3,2]-r[4,2])):
                lag=20.*wl[w]*(N-1)/abs(du)
                real,imag,edge,mismatch=terms(wave,mask,a,lag)
                c=real+(-1j if du>0 else 1j)*imag
                c*=np.exp(-40j*np.pi*(r[0,1-a]-chief[1-a]))
                bundle[m,a,w]=[c.real,c.imag,edge,mismatch]
    Z=np.mean(bundle[:,:,:,:2],axis=2)
    M=np.linalg.norm(Z,axis=2)
    b=Z/M[:,:,None]
    phase=1.-bundle[:,:,:,2:].sum(axis=3)-(bundle[:,:,:,:2]*b[:,:,None,:]).sum(axis=3)
    pieces=np.concatenate((bundle[:,:,:,2:],phase[:,:,:,None]),axis=3)
    parts=pieces.mean(axis=2)
    deficit=1.-M
    assert abs(deficit-parts.sum(axis=2)).max()<1.e-12 and np.min(pieces)>-1.e-12
    s0=float(np.mean(deficit**2))
    shares=(deficit[:,:,None]*parts).mean((0,1))/s0
    assert abs(sum(shares)-1.)<1.e-12
    return dict(score=s0,MTF=M.tolist(),mean_deficit=float(deficit.mean()),mean_components=parts.mean((0,1)).tolist(),
                shares=shares.tolist(),by_field=parts.tolist(),by_field_and_wave=pieces.tolist())

def run(key):
    assert key.startswith(('x4','s4'))
    r=json.load(open('models/'+key+'.report.json'))
    assert r['eligible']and r['official']
    s,j,R=fixed(r)
    active=split((s,j,R))
    ref=np.asarray([r['mtf'][a]for a in ('tangential','sagittal')]).T
    delta=np.max(abs(ref-active['MTF']))
    assert delta<1.e-8 and abs(active['score']-r['score'])<1.e-10
    I=load(key)[1]
    assert I[2]==grey
    row=np.flatnonzero(s[:,3]!=1.)[2]
    equivalent=s.copy();equivalent[row,5:]=alpha[names.index('MISC:Rubin-clear')]
    clear=split((equivalent,j,R))
    uniform=s.copy();uniform[:,5:]=0.
    flat=split((uniform,j,R))
    # A symmetric product rule splits the finite score change exactly.
    terms0,terms1=np.array(clear['by_field']),np.array(active['by_field'])
    factors=(terms1+terms0).sum(2)
    gain=((terms0-terms1)*factors[:,:,None]).mean((0,1))
    assert abs(gain.sum()-(clear['score']-active['score']))<1.e-12
    d=dict(key=key,N=256,labels=['unpaired endpoint power','paired amplitude mismatch','common-frame phase mismatch'],
        max_prescribed_difference=float(delta),active=active,clear_third=clear,uniform_diagnostic=flat,third_gains=gain.tolist())
    Path('runs/'+key+'_loss.json').write_text(json.dumps(d,indent=1)+'\n')
    print(key,'loss',active['score'],'shares',np.round(active['shares'],6),'gain',gain,flush=True)
if __name__=='__main__':
    for tag in sys.argv[1:]:run(tag)

