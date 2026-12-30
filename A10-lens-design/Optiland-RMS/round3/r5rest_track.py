"""Close the 80 mm track deficit after exact 7 to 6 reduction.

For fixed internal spacing, the B entry of the transfer matrix is affine
in each individual *internal* surface power. Neither external power enters B.
Choose a shorter physical gap, restore B at one internal pivot and then use
the external powers to recover A and D. C follows from determinant one.
"""
import numpy as np,sys
from r5rest_trace import qc,config,OUT
from r5rest_chart import S
from r5rest_reduce import reduce,raw,REF

def transfer(x):
    n=x.shape[0]
    a=np.ones(n);b=np.zeros(n);c=b.copy();d=a.copy()
    for i in range(12):
        p=x[:,i]*(S if not i%2 else -S)
        c-=p*a;d-=p*b
        if i<11:
            g=x[:,12+i]/(1.65 if not i%2 else 1.)
            a+=g*c;b+=g*d
    return np.column_stack((a,b,c,d))

def track(x,I):
    m=transfer(x)
    bfd=-m[:,0]/m[:,2]+x[:,24]*.05
    scale=-m[:,2]*config['efl']
    cost=(x[:,12:23:2]*qc.G[I,1]/1.65).sum(1)+x[:,13:23:2].sum(1)+bfd
    return cost*scale,bfd*scale,scale

def restore(x,I,mask,goal=79.8):
    n=len(x)
    start=transfer(x)
    T,D,s=track(x,I)
    delta=(T-goal)/s
    gaps=x[:,13:23:2]
    k=13+2*int(gaps[0].argmax())
    assert (gaps.argmax(1)==(k-13)//2).all() and not mask & 1<<((k-13)//2)
    y=x.copy()
    y[:,k]-=delta
    y[:,[0,11]]=0.
    before=transfer(y)
    A,B,C,F=start.T
    best=np.full(n,np.inf);pivots=np.full(n,-1,int)
    out=y.copy()
    for j in range(1,11):
        # Neither face of an existing bond may be adjusted independently.
        if mask&(1<<((j-1)//2)):continue
        z=y.copy()
        z[:,j]+=1.
        slope=transfer(z)[:,1]-before[:,1]
        good=abs(slope)>1e-10
        z[:,j]=y[:,j]+np.divide(B-before[:,1],slope,where=good,out=np.zeros(n))
        inter=transfer(z)
        z[:,0]=(inter[:,0]-A)/(S*B)
        z[:,11]=(F-inter[:,3])/(S*B)
        change=((z[:,:12]-x[:,:12])**2).sum(1)
        good &= (change<best)&(y[:,k]>=0.)
        out[good]=z[good];best[good]=change[good];pivots[good]=j
    ok=pivots>=0
    if ok.any():
        after=transfer(out[ok])
        h,d2,_=track(out[ok],I[ok])
        assert abs(h-goal).max()<3e-9
        assert abs(d2-D[ok]).max()<3e-9
        assert abs(after-start[ok]).max()<3e-9
    return out,ok,pivots,best
def validate():
    out=[]
    x=raw()
    original=sum(a[1] for a in REF['lens'])
    for j in (1,3,5):
        X,I,mask,slot,colour,petz,t=reduce(j)
        L=x[3][j:j+2]@qc.G[x[0][j:j+2],1]+x[4][j]
        lower=(original-L+t['B'])*49.5/t['efl']
        assert lower>80
        T,D,_=track(X,I)
        assert (T>=lower).all()
        Y,ok,pivots,w=restore(X,I,mask)
        m=transfer(Y[ok])-transfer(X[ok])
        h,d,_=track(Y[ok],I[ok])
        assert abs(d-D[ok]).max()<1.e-8
        values,counts=np.unique(pivots[ok],return_counts=True)
        ss=dict(j=j,reduction=t,isolated_original_length=L,lower_n1=lower,
                direct_track_mm=[T.min(),T.max()],samples=len(X),solved=int(ok.sum()),
                pivot_counts=dict(zip(map(str,values),map(int,counts))),
                track_abs_error=float(abs(h-79.8).max()),max_abcd_abs_error=float(abs(m).max()),
                retained_bfd_mm=float(d.min()),best_weighted_change=w.min())
        print(ss,flush=True)
        out.append(ss)
    qc.save(OUT/'track.json',out)
if __name__=='__main__':validate()
