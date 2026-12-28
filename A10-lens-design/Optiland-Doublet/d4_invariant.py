"""Exact two-colour paraxial identity and an exclusion test for pupil reversal.

The identities use the actual three indices, never linearized material data.
The reversal implication has explicit hypotheses. Designs failing any sign
test must be searched separately, not silently discarded.
"""
from d4_inverse import *

def analyze(x,L,extra=False):
    n,m=L[...,0,:],L[...,1,:]
    t,b,d=x[...,3,None]*10.,x[...,4,None]*10.,x[...,5,None]*10.
    c1=x[...,0,None]*.01
    c2=x[...,1,None]*.01
    c3=x[...,2,None]*.01
    f=x[...,8,None]+100.
    h=1.-t*(n-1.)*c1/n
    u=(n-1.)*(h*c2-c1)
    B=h+b*u
    w=u-(m-1.)*B*c3
    A=B+d*w/m
    c4=-(w[...,1:2]+1./f)/(A[...,1:2]*(m[...,1:2]-1.))
    p=-w-(m-1.)*A*c4
    q=(m-1.)*(c3-c4+d*(m-1.)*c3*c4/m)
    D=A/p
    alpha=(n[...,0:1]-n[...,2:3])/(n-1.)
    beta=(m[...,0:1]-m[...,2:3])/(m-1.)
    # W=y_F p_C-y_C p_F with p as *positive focusing power* below.
    W=p[...,0]*A[...,2]-p[...,2]*A[...,0]
    def product(z):return z[...,0]*z[...,2]
    energy=[]
    for k,j in [(0,2),(2,0)]:
        a,v=alpha[...,k],beta[...,k]
        energy.append(np.stack((a*product(1.-h)/t[...,0],
          v*product(A-B)/d[...,0],v*b[...,0]*product(u),
          (v-a)*h[...,j]*u[...,k],v*p[...,k]*A[...,j]),-1))
    energy=np.stack(energy,-2)
    balance=np.abs(W[...,None]-energy.sum(-1))
    # Entrance displacement from the transfer of a unit initial angle
    # at zero ray height. Do not divide through the chief-ray pole.
    v=t/n
    r=1.+(n-1.)*c2*v
    e=v+b*r
    j=e+d*(r-(m-1.)*c3*e)/m
    H=np.stack((h[...,1],B[...,1],A[...,1]),-1)
    R=np.stack((v[...,1],e[...,1],j[...,1]),-1)
    shift=-R/H

    sign=np.sign(u[...,1:2])
    ok={
      'positive_foci':np.all(p>0.,-1)&(A[...,1]>0.),
      'long_focus':(beta[...,0]*D[...,2]>.100000001)&(beta[...,2]*D[...,0]>.100000001),
      'colour':abs(D[...,0]-D[...,2])<=.100000001,
      'power':np.all(sign*u>0.,-1),
      'index_order':np.all(((alpha-beta)*sign)[...,[0,2]]>0.,-1),
      'rear_slope':product(w)>=0.,
      'material_order':((alpha[...,1]-beta[...,1])*u[...,1]>0.)&(u[...,1]*q[...,1]>0.),
    }
    covered=np.all(np.stack(list(ok.values()),-1),-1)
    if np.any(covered):
        assert np.all(H[covered]>0.)
        assert np.all(shift[covered]<0.)
    score=np.maximum(1.e-6,np.sum(abs(energy),-1))
    result=dict(bits=ok,covered=covered,shift=shift,heights=H,terms=energy,W=W,identity=balance/score,
                field=B,focus=D,slope=w,alpha=alpha,beta=beta,p=p,u=u)
    if extra:
        # telescoping optical distances over the three consecutive intervals
        alt=-np.cumsum(np.stack([t[...,0]/(n[...,1]*h[...,1]),b[...,0]/(h[...,1]*B[...,1]),
          d[...,0]/(m[...,1]*B[...,1]*A[...,1])],-1),axis=-1)
        result.update(alt=alt,bend=h,thick=q)
    return result
def counts(x,i):
    info=analyze(x,G[i],True)
    B=info['bits'];c=info['covered']
    cross=(info['heights']<0.).any(-1)
    real=B['material_order']&B['colour']
    e=np.max(abs(info['shift']-info['alt'])/np.maximum(1.,abs(info['alt'])))
    return dict(n=len(i),crossings=int(cross.sum()),nominal=int(real.sum()),eligible_for_lemma=int(c.sum()),
         reversal=int((info['shift']>0.).any(-1).sum()),near_nominal_reversals=int((real&(info['shift']>0.).any(-1)).sum()),
         uncovered_nominal=int((real&~c).sum()),fail_reasons={k:int((real&~m).sum())for k,m in B.items()},
         max_error=float(info['identity'].max()),transfer_error=float(e))


def test(tag='d4Inv'):
    n=G[unique]
    d=(n[:,0:1]-n[:,2:3])/(n-1.)
    z=np.sign(d[:,None]-d)
    excluded=((z!=z[:,:,1:2]).any(-1)&(z[:,:,1]!=0))
    summary=dict(exact_spectra=len(n),minimum_angular_dispersion=np.min(d,0).tolist(),
       simple_cutoff_mm=(.100000001/np.min(d)).item(),abbe_order_exceptions=int(excluded.sum()),models={},groups={})
    print('catalog',summary,flush=True)
    for name in ['r3limit','d4plane0','d4exp2','d4exp1','d4contractI','d4expR','d4contractR','d4alt']:
        x,i,s=load(name)
        doc=analyze(x,G[i],True)
        summary['models'][name]={k:np.asarray(v).tolist()for k,v in doc.items()if k!='bits'}
        print(name,bool(doc['covered']),doc['shift'],doc['W'],max(doc['identity']),flush=True)
    for src in ['d4IX0','d4TX0','d4IXF','d4IXR','d4TXF','d4TXR','d4C0','d4E0','d4warm']:
        a=np.load('models/'+src+'.npz')
        q=counts(a['z'],a['I']);summary['groups'][src]=q
        print(src,q['n'],q['eligible_for_lemma'],q['uncovered_nominal'],q['max_error'],flush=True)
    rng=np.random.default_rng(847281)
    m=240000
    X=rng.uniform(-1.,1.,(m,9))
    X[:,:3]*=5.
    X[:,3:6]=.22+np.power((1.+X[:,3:6])*.5,2.)*[30.,40.,28.]
    J=rng.choice(unique,(m,2))
    q=counts(X,J);summary['stress']=q
    print('stress',q,flush=True)
    assert q['max_error']<1.e-8 and q['transfer_error']<1.e-6
    P.joinpath(tag+'_lemma.json').write_text(json.dumps(summary,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':test(*sys.argv[1:])

