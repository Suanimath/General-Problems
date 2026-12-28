"""Separate optical engineering diagnostic for uncoated single-pass losses.

Calculates a product of mean s- and p-polarized interface transmittances.
Neglects coherent narrow-gap interference, coatings, multiple reflections
and polarization state carried across interfaces. No judge is affected.
"""
from optical import *

def interface_losses(s,j,R,f,w,P):
    r=beam(s,j,R,f,w,P)
    Q=np.column_stack((r[:,:2],np.zeros(len(P))))
    V=np.column_stack((r[:,2:4],np.sqrt(1.-np.sum(r[:,2:4]**2,axis=1))))
    tr=np.ones((len(s),len(P)));ctmin=np.ones(len(s))
    for i in range(len(s)-1,-1,-1):
        c=s[i,0];Q[:,2]+=s[i,1]
        a=Q[:,2]-.5*c*np.sum(Q**2,axis=1);b=V[:,2]-c*np.sum(V*Q,axis=1)
        ct=np.sqrt(b*b+2.*c*a);ctmin[i]=ct.min()
        Q-=V*(2.*a/(b+ct))[:,None]
        if i==j:assert np.max(abs(Q[:,:2]-R*P))<2.e-8
        N=-c*Q;N[:,2]+=1.
        ni=1. if i==0 else s[i-1,2+w];nt=s[i,2+w]
        eta=nt/ni
        ci=np.sqrt(1.-eta*eta*(1.-ct*ct))
        V=eta*V+(ci-eta*ct)[:,None]*N
        Rs=((ni*ci-nt*ct)/(ni*ci+nt*ct))**2
        Rp=((nt*ci-ni*ct)/(nt*ci+ni*ct))**2
        tr[i]=1.-.5*(Rs+Rp)
    assert np.max(abs(V-np.array([0.,np.sin(np.deg2rad(f)),np.cos(np.deg2rad(f))])))<2.e-8
    assert tr.min()>0 and tr.max()<=1.
    return r[:,5]**2,tr,ctmin
def report(key):
    assert key.startswith(('x4','s4'))
    s,j,R=get(key)
    u,w=np.polynomial.legendre.leggauss(24)
    az=np.arange(96)*np.pi/48.
    P=np.column_stack([np.outer(np.sqrt((u+1.)/2.),np.sin(az)).ravel(),np.outer(np.sqrt((u+1.)/2.),np.cos(az)).ravel()])
    weights=np.repeat(w,96)/(2.*96)
    ring=np.column_stack([np.sin(az),np.cos(az)])
    P=np.vstack((P,ring));weights=np.r_[weights,np.zeros(len(ring))]
    info=[]
    for f in (0.,10.,20.,30.):
        for i in range(3):
            a,t,ct=interface_losses(s,j,R,f,i,P)
            through=a*np.prod(t,axis=0)
            info.append(dict(field=f,wave=i,bulk=float(a@weights),uncoated=float(through@weights),
                 lightest=float(max(through)),darkest=float(min(through)),interface_power=(t@weights).tolist(),
                 interface_min=t.min(axis=1).tolist(),transmitted_cosine_min=ct.tolist()))
    out=dict(key=key,model='Uncoated independent surface mean s/p transmission, scalar incoherent approximation',
        minimum_bulk=min(t['bulk']for t in info),minimum_uncoated=min(t['uncoated']for t in info),
        minimum_ray=min(t['darkest']for t in info),minimum_cosine=min(min(t['transmitted_cosine_min'])for t in info),fields=info)
    Path('runs/'+key+'_fresnel.json').write_text(json.dumps(out,indent=1)+'\n')
    print(key,out['minimum_bulk'],out['minimum_uncoated'],out['minimum_ray'],out['minimum_cosine'],flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:report(key)

