"""Separate the effects of fixed-amplitude spectral registration, phase,
attenuation and scalar throughput on the *unmodified* polychromatic score.
All diagnostic intensity perturbations remain offline. No change to pupils
or materials in the saved designs.
"""
from s4_rear import *
from optical import pixels,para,beam,path,wl
from s4_lagrange import nnls, SCALES

def signatures(s,j,R,N,nu=20.):
    P,mask=pixels(N)
    p=np.vstack(([0.,0.],[0.,1.],[0.,-1.],[1.,0.],[-1.,0.],P))
    xp=para(s,j)[-1]
    Z=np.zeros((4,2,3,3),complex)
    T=np.zeros((4,3,3)); Ap=np.zeros((4,2,3))
    loci=np.flatnonzero(s[:,3]!=1.)[[2,7]]
    for k,f in enumerate([0.,10.,20.,30.]):
        for w in (1,0,2):
            r=beam(s,j,R,f,w,p)
            if w==1:chief=r[0,:2]
            a=r[5:,5]
            depth=[]
            for index in loci:
                v=s.copy();v[:,5+w]=0.;v[index,5+w]=s[index,5+w]
                depth.append(np.log(beam(v,j,R,f,w,p)[5:,5]))
            L=np.stack([np.ones(len(a)),*depth])
            T[k,w]=L@(a*a)/len(a);T[k,w,1:]*=2.
            W=np.zeros((3,N,N),complex)
            W[:,mask]=L*a*np.exp((2j*np.pi/wl[w])*path(r[5:],r[0],xp))
            for axis,du in enumerate((r[1,3]-r[2,3],r[3,2]-r[4,2])):
                A=W if not axis else W.transpose(0,2,1)
                lag=nu*wl[w]*(N-1)/abs(du)
                num=np.zeros(3,complex)
                for m in (int(lag),int(lag)+1):
                    wt=1.-abs(m-lag)
                    b=A[:,:-m];c=A[:,m:].conj()
                    num[0]+=wt*(b[0]*c[0]).sum()
                    num[1:]+=wt*((b[1:]*c[0]).sum((1,2))+(b[0]*c[1:]).sum((1,2)))
                    Ap[k,axis,w]+=wt*np.abs(b[0]*c[0]).sum()

                E=T[k,w,0]*len(a)
                Ap[k,axis,w]/=E;num/=E
                num[1:]-=num[0]*T[k,w,1:]/T[k,w,0]
                if du>0:num=num.conj()
                Z[k,axis,w]=num*np.exp(-2j*np.pi*nu*(r[0,1-axis]-chief[1-axis]))
    z=Z.mean(2)
    M=abs(z[:,:,0])
    J=(z[:,:,0,None].conj()*z[:,:,1:]).real/M[:,:,None]
    defect=1.-M;gain=-2.*(defect[...,None]*J).mean((0,1))
    order=np.unravel_index(T[:,:,0].argmin(),(4,3))
    share=abs(Z[...,0]).mean(2)
    return dict(N=N,score=np.mean(defect**2),registered_limit=np.mean((1.-share)**2),
        flat_phase_limit=np.mean((1.-Ap.mean(2))**2),gradient_log_alpha=gain.tolist(),
        registered_complex=np.stack([Z[...,0].real,Z[...,0].imag],axis=-1).tolist(),
        T=T[:,:,0].tolist(),T_min=T[order][0],Tmin_gradient=T[order][1:].tolist(),
        projected_ratio=float(gain[0]/gain[1]),mtf=M.tolist(),gradients_per_mtf=J.tolist())

def balance(src,N='256'):
    y,I=read(src)
    cfg=json.loads(Path('models/'+src+'.json').read_text())
    s,j,R=(physical2 if cfg.get('contacts')==[3,7] else joint)(y,I)
    d=signatures(s,j,R,int(N))
    assert abs(d['score']-mtf((s,j,R),int(N))['score'][0])<2.e-11
    # Check the offline derivative at fixed geometry. The final models always use catalogue absorption.
    fd=[]
    for k in np.flatnonzero(s[:,3]!=1.)[[2,7]]:
        a,b=s.copy(),s.copy();eps=1.e-4
        a[k,5:]*=np.exp(eps);b[k,5:]*=np.exp(-eps)
        fd.append((mtf((a,j,R),int(N))['score'][0]-mtf((b,j,R),int(N))['score'][0])/(2.*eps))
    d.update(src=src,fd=fd)
    assert np.max(abs(np.asarray(fd)-d['gradient_log_alpha']))<1.e-9
    Path('runs/'+src+'_balance'+N+'.json').write_text(json.dumps(d,indent=1)+'\n')
    print('balance',src,N,d['score'],d['registered_limit'],d['flat_phase_limit'],fd,d['T_min'],flush=True)


def substitute(src,dst,other='x4solar',digits='6'):
    """Copy specified materials from a real prescription, power compensate."""
    from model import transfer,save
    y,I=read(src);J=I.copy()
    b,K=read(other)
    for d in digits:J[int(d)-1]=K[int(d)-1]
    z=transfer(y[:33],G[I],G[J])
    h=np.r_[z,y[33:]]
    cfg=json.loads(Path('models/'+src+'.json').read_text())
    double=cfg.get('contacts')==[3,7]
    combine=join2 if double else merge
    h=combine(h)
    job,_=setup_rear(src,double)
    s,j,R=(physical2 if double else joint)(h,J)
    d=mtf((s,j,R),64)
    print('swap',src,dst,digits,other,d['score'][0],flush=True)
    assert not Path('models/'+dst+'.json').exists()
    save(dst,h[:33],J,13,*h[33:],joint=True,contact_after_element=3,contacts=[3,7] if double else [3],
         predicted=d['score'][0],gap=cfg['gap'],margin=None)
    np.savez('models/'+dst+'.npz',Y=h[None],I=J,src=dst)

