"""Map the pupil-amplitude sensitivity independent of refraction.

For a chosen prescription the physical distances through each glass are
obtained by tracing a unit attenuation coefficient in turn. Sensitivities
refer only to the change in Beer absorption, not to a material substitution.
"""
from pathlib import Path
from itertools import combinations
import json,sys
import numpy as np
from optical import beam,pixels,para,wl,path,mtf,get

def stamp(label,N=64):
    s,stop,R=get(label)
    rows=np.flatnonzero(s[:,3]!=1.)
    Q=para(s,stop)[2]
    p0,mask=pixels(N)
    ids=np.full(mask.shape,-1,dtype=int);ids[mask]=range(len(p0))
    p=np.vstack(([[0,0],[0,1],[0,-1],[1,0],[-1,0]],p0))
    trace=[]
    for field in [0,10,20,30]:
        rays=[];wave=[]
        for w in range(3):
            r=beam(s,stop,R,field,w,p)
            L=[]
            for i in rows:
                unit=s.copy()
                unit[:,5:]=0.;unit[i,5:]=.1
                L.append(-20*np.log(beam(unit,stop,R,field,w,p0)[:,5]))
            L=np.array(L).T.copy()
            assert np.max(abs(np.exp(-.5*(L@s[rows,w+5]))-r[5:,5]))<1.e-12
            rays.append((r,L))
        y0=rays[1][0][0,1]
        for w,(r,L) in enumerate(rays):
            phi=2*np.pi*path(r[5:],r[0],Q)/wl[w]
            direction=[]
            for u,du in enumerate([r[1,3]-r[2,3],r[3,2]-r[4,2]]):
                a=(N-1)*20.*wl[w]/abs(du)
                k=int(a);t=a-k
                jx=ids if not u else ids.T
                ii=[];jj=[];ww=[]
                for l,v in ((k,1.-t),(k+1,t)):
                    both=(jx[:-l]>=0)&(jx[l:]>=0)
                    ii.append(jx[:-l][both]);jj.append(jx[l:][both])
                    ww.append(np.full(both.sum(),v))
                x,y=np.hstack(ii),np.hstack(jj);reg=40*np.pi*(r[0,1]-y0) if not u else 0.
                dphi=(phi[x]-phi[y])*(-1 if du>0 else 1)-reg
                direction.append((x,y,np.hstack(ww)*np.exp(1j*dphi)))
            wave.append((L,direction))
        trace.append(wave)
    return s[rows,5:].copy(),trace

def evaluate(stamp,a,diff=False):
    Z=np.zeros((4,2),complex);grad=np.zeros((4,2,8,3),complex)
    for f,b in enumerate(stamp):
        for w,(L,d) in enumerate(b):
            A=np.exp(-.5*(L@a[:,w]))
            E=A@A;mu=(A*A)@L/E
            for j,(x,y,c) in enumerate(d):
                q=c*(A[x]*A[y]/(3*E));Z[f,j]+=q.sum()
                if diff:grad[f,j,:,w]=q.sum()*mu-.5*q@(L[x]+L[y])
    M=abs(Z);v=np.mean((1.-M)**2)
    if not diff:return float(v)
    return float(v),np.einsum('ab,abij->ij',.25*(M-1)*Z.conj()/M,grad).real

def main(label,N=64):
    alpha,trace=stamp(label,N)
    source=json.load(open('models/'+label+'.json'))
    grey=np.array(json.load(open('runs/bulk_power.json'))['known']['MISC:Rubin-grey'])
    base,grad=evaluate(trace,alpha,True)
    direct=mtf(get(label),N)['score'][0]
    assert abs(base-direct)<1.e-12
    unit=np.random.default_rng(2931).normal(size=(8,3))
    gradcheck=(evaluate(trace,alpha+2.e-5*unit)-evaluate(trace,alpha-2.e-5*unit))/4.e-5
    err=abs(gradcheck-(grad*unit).sum())
    assert err<1.e-9,err
    values={}
    for m in range(1,3):
        for ids in combinations(range(8),m):
            alt=alpha.copy();alt[list(ids)]=grey
            score=evaluate(trace,alt)
            values[''.join(str(k+1)for k in ids)]=score
    transparent=evaluate(trace,alpha*0.)
    out=dict(key=label,ids=source['ids'],N=N,base=base,transparent=transparent,grad=grad.tolist(),derivative_error=err,
             grey_extinction_only=values,remarks='Fixed original n and ray trajectories, no substitute glass claims')
    Path('runs/x4map_'+label+'_'+str(N)+'.json').write_text(json.dumps(out,indent=2)+'\n')
    print(label,N,base,transparent,[(k,round(1.e6*(v-base),1))for k,v in values.items()if len(k)==1],
        sorted(values.items(),key=lambda kv:kv[1])[:3],flush=True)

if __name__=='__main__':
    for k in sys.argv[2:]:main(k,int(sys.argv[1]))
