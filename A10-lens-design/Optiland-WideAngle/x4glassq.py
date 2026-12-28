"""Reverse-trace tangential wavevector q=n sin(angle) at the shared face.
Report quadrature estimates of pupil area at q>1, which cannot pass through
an air layer with the same local surface normal.
"""
from x4glue import actual
from optical import beam
import json,sys,numpy as np
from pathlib import Path

def qvalue(s,j,R,t,w,P):
    r=beam(s,j,R,t,w,P)
    Q=np.column_stack((r[:,:2],np.zeros(len(r))))
    V=np.column_stack((r[:,2:4],np.sqrt(1.-np.sum(r[:,2:4]**2,axis=1))))
    for i in range(len(s)-1,j-1,-1):
        c=s[i,0];Q[:,2]+=s[i,1]
        a=Q[:,2]-.5*c*np.sum(Q**2,axis=1);b=V[:,2]-c*np.sum(V*Q,axis=1)
        ct=np.sqrt(b*b+2.*c*a)
        Q-=V*(2.*a/(b+ct))[:,None]
        N=-c*Q;N[:,2]+=1.
        ni=s[i-1,2+w];nt=s[i,2+w]
        eta=nt/ni;ci=np.sqrt(1.-eta*eta*(1.-ct*ct))
        V=eta*V+(ci-eta*ct)[:,None]*N
    assert np.max(abs(Q[:,:2]-R*P))<1.e-8
    qin=ni*np.linalg.norm(np.cross(V,N),axis=1)
    qout=nt*np.sqrt(np.maximum(1.-ct*ct,0.))
    assert np.max(abs(qin**2-qout**2))<1.e-10
    assert qin.max()<min(ni,nt)
    return qin,r[:,5]**2

def test(key,order):
    s,j,R=actual(key)
    u,weights=np.polynomial.legendre.leggauss(order)
    phi=np.arange(4*order)*np.pi/(2*order)
    unit=np.column_stack((np.sin(phi),np.cos(phi)))
    P=np.vstack(((unit[None,:,:]*np.sqrt((1.+u[:,None,None])*.5)).reshape(-1,2),unit))
    W=np.r_[np.repeat(weights,4*order)/(8.*order),np.zeros(4*order)]
    rows=[]
    for f in [0.,10.,20.,30.]:
        for w in range(3):
            q,T=qvalue(s,j,R,f,w,P)
            m=q.argmax();exceeds=q>1.
            rows.append(dict(field_deg=f,wavelength_index=w,max_q=float(q[m]),witness=P[m].tolist(),
                area_fraction=float(W@exceeds),bulk_power_fraction=float((W*T)@exceeds/(W@T)),
                n_before=float(s[j-1,2+w]),n_after=float(s[j,2+w])))
    return rows

def run(key):
    assert key.startswith(('x4','s4'))
    mid=test(key,64);fine=test(key,128)
    peak=max(fine,key=lambda a:a['max_q'])
    diff=max(abs(a['area_fraction']-b['area_fraction'])for a,b in zip(mid,fine))
    doc=dict(key=key,peak=peak,quadrature_sizes=[[64,256],[128,512]],max_area_difference=diff,rows=fine,coarse=mid)
    Path('runs/'+key+'_glassq.json').write_text(json.dumps(doc,indent=1)+'\n')
    print(key,round(peak['max_q'],6),round(peak['area_fraction'],6),round(diff,6),flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:run(key)

