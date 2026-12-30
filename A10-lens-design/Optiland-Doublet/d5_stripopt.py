"""Conditional minimization in C and v, with the actual F-C focus
difference imposed before ranking. Fixed-pupil angular and aperture filters
are only necessary screens. Stationary roots and endpoints get direct
forward checks. A feasible optical score still requires ray tracing."""
from d5_scaleexact import *
def bounds_cv(L,R,C,v,f,which,restrict=True,order=1):
    rho,H,l,W=R.T;n,m=L[:,:,1].T
    h,U,B,Z,T,r=prepare(L,R)
    u=U[:,1];b=B[:,1];z=Z[:,1]
    sign=np.broadcast_to(order,(len(L),))
    if which=='C':
        a=b+z*v
        lo=np.maximum(np.maximum(W/8.,v/9.),.08)
        hi=np.minimum(np.minimum(f*H/2.000001,v*m*f/2.000001),f/6.25/np.maximum(1.,abs(rho)))
        hi=np.where((a>.4)&(a<4.)&(sign*u>0.)&(abs(b)>1.e-8),hi,-1.)
        # Isolated rear power sign uses sign*(1+C*u-v*lambda*(m-1))/A.
        if restrict:
            lo=np.maximum(lo,(v*l*(m-1.)-1.+1.e-10*sign)/u)
    else:
        lo,hi=fd.bounds(L,R,C,f,b,z*C,restrict=restrict)
        lo=lo*C;hi=hi*C
        hi=np.where((sign*u>0.)&(C>.079999)&(C<=f/6.25/np.maximum(1.,abs(rho)))&
              (H*f>=2.*C)&(W<8.*C)&(abs(b)>1.e-8),hi,-1.)
    return lo,hi
def allroots6(P,x0,x1):
    low=max(0.,float(np.min(x0))-1.e-8)
    high=float(np.max(x1))+1.e-8
    i,j,x=proots(P,low,high)
    ok=(x>=x0[i]-2.e-10)&(x<=x1[i]+2.e-10)
    return i[ok],np.clip(x[ok],x0[i[ok]],x1[i[ok]])
def elastic(pre,s,f,which,cap,offset,lo,hi):
    # Both sides are kept. A repeated root may fail to enter the
    # numerical list, so use these values for proposals only.
    a,b,*_=fc_coeff(pre,s,f,which,offset,cap)
    ii=[];xx=[]
    for p in [a,b]:
        i,x=allroots6(p,lo,hi)
        ii.append(i);xx.append(x)
    return np.concatenate(ii),np.concatenate(xx)
def conditional(L,R,C,v,f,goal,nom,which='C',cap=.099995,offset=0.,force=True,order=1):
    N=len(L);best=np.full(N,np.inf)
    result=C.copy() if which=='C'else v.copy()
    low,high=bounds_cv(L,R,C,v,f,which,True,order)
    idx=np.flatnonzero(np.isfinite(low+high)&(low>0.)&(high>=low))
    tag=np.full(N,-1,int)
    if not len(idx):return result,best,tag
    a,b,c,d,lo,hi=[p[idx]for p in (L,R,C,v,low,high)]
    start,s=(c,d)if which=='C'else(d,c)
    pre=prepare(a,b)
    base=np.arange(len(idx));labels=[base,base,base]
    proposal=[np.clip(start,lo,hi),lo,hi]
    if which=='C':
        R0=powers(a,b,d,f,goal,nom)
        p=station(R0)
    else:
        R0,B,z=fd.profile(a,b,c,f,goal8(goal,nom,f))
        eq=fd.polyco(R0,B,z)[0]
        p=eq/(c[:,None]**np.arange(eq.shape[1]))
    j,t=allroots6(p,lo,hi);labels.append(j);proposal.append(t)
    if force:
        j,t=elastic(pre,s,f,which,cap,offset,lo,hi)
        labels.append(j);proposal.append(t)
    i=np.concatenate(labels);x=np.concatenate(proposal)
    kind=np.repeat(np.arange(len(labels)),[len(w)for w in labels])
    cv,vv=(x,s[i])if which=='C'else(s[i],x)
    A,P=read_power(split_pre(pre,i),cv,vv)
    d0=fc_value(A,P,f)
    good=np.isfinite(d0)&(np.min(abs(P),axis=1)>1.e-10)
    if force:good&=abs(d0-offset)<=cap+2.e-7
    y=np.flatnonzero(good);r=i[y]
    if not len(y):return result,best,tag
    c0,v0=cv[y],vv[y]
    # Rebuild the actual geometry at all retained extrema. This check
    # does not evaluate the derivative polynomial as a surrogate cost.
    model=cv6(a[r],b[r],c0,v0)
    w=amplitudes6(model,a[r],f,goal,nom)
    val=np.sum(w*w,axis=1);val[~np.isfinite(val)]=np.inf
    np.minimum.at(best,idx[r],val)
    k0=np.full(N,len(y),int)
    win=(val==best[idx[r]])&np.isfinite(val)
    np.minimum.at(k0,idx[r[win]],np.flatnonzero(win))
    ok=np.flatnonzero(k0<len(y));selected=y[k0[ok]]
    result[ok]=x[selected];tag[ok]=kind[selected]
    return result,best,tag
def evaluate_cv(L,R,C,v,f,goal,nom):
    y=cv6(L,R,C,v);w=amplitudes6(y,L,f,goal,nom)
    return np.sum(w*w,1),fc_value(*independent_cv(L,R,C,v),f)
def compare(tag='d5_stripLine',count='1500'):
    d=srcdata('d5_bestApex');goal,nom=targets(d,'cal0.4')
    ids=np.random.default_rng(87322).choice(len(pairs(1)),int(count),False)
    I=pairs(1)[ids];I[0]=load('d5_bestApex')[1]
    f=d['f'];L=G[I];n,m=L[:,:,1].T
    shape=normalized(d['x'])[0];R=np.tile(shape,(len(L),1))
    C=np.full(len(L),f*d['x'][1]/100.)
    v=C*10.*d['x'][5]/(m*f)
    out=dict(count=len(I),seed=87322,tests=[])
    for axis in ('C','v'):
        for use in (False,True):
            val,b,j=conditional(L,R,C,v,f,goal,nom,axis,force=use)
            good=np.isfinite(b)
            cc,vv=(val,v)if axis=='C'else(C,val)
            energy,fc=evaluate_cv(L,R,cc,vv,f,goal,nom)
            diff=abs(b[good]-energy[good])/(1.+energy[good])
            assert np.max(diff)<1.e-7 and good[0]
            if use:assert abs(fc[good]).max()<=.1
            lo,hi=bounds_cv(L,R,C,v,f,axis)
            best=np.full(len(b),np.inf);seen=(lo<=hi)&(lo>0.)
            grid=np.linspace(0.,1.,257)
            for a in range(0,len(I),256):
                sl=np.flatnonzero(seen[a:a+256])+a
                if not len(sl):continue
                t=lo[sl,None]*(1.-grid)+hi[sl,None]*grid
                ix=np.repeat(sl,len(grid))
                cc,vv=(t.ravel(),v[ix])if axis=='C'else(C[ix],t.ravel())
                y,d0=evaluate_cv(L[ix],R[ix],cc,vv,f,goal,nom)
                if use:y[abs(d0)>.099995]=np.inf
                best[sl]=y.reshape(len(sl),-1).min(1)
            both=np.isfinite(best)
            gap=(b[both]-best[both])/(1.+best[both])
            lost=int(sum(gap>1.e-7))
            row=dict(axis=axis,focus=use,feasible=int(sum(good)),grid=int(sum(both)),missed=lost,
               better=int(sum(good&~both)),upper=float(max(gap)),boundary=int(sum(j==4)),
               anchor=[float(val[0]),float(b[0]),float(fc[0])],min=float(min(b)),error=float(diff.max()))
            print(row,flush=True);out['tests'].append(row)
            assert lost<.005*len(b)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
