"""Eliminate a chromatic power crossing with a shared stop on surface
2 (last interface of the first element). The chief is traced *back*
analytically at 3 degrees. All endpoints and square-root enclosures are
rational. Post-filtering never assumes real or paraxial back foci agree.
"""
from d5_cross import *
from math import isqrt
from collections import defaultdict,Counter
def lo(x):
    assert x>=0
    return Q(isqrt((x.numerator<<74)//x.denominator),1<<37)
def trim(x):return Q((x.numerator<<38)//x.denominator,1<<38)
def ceil(x):return -trim(-x)
def run(tag='d5_vertex',bins='16'):
    import time
    tic=time.monotonic()
    theta3()
    data=defaultdict(list)
    b0=Q('.06171');s0=Q('3.998');T=Q(20000);eps=Q('.10001')
    sa=Q('.05233');R0=Q('6.2499')
    for i in unique:
        F,n,C=map(Q,G[i])
        S=F+C;d=F-C;beta=d/(C-1)
        assert beta<b0 and S/beta>s0/b0 and beta/S**2<b0/s0**2
        dk=d/(F*C);assert dk<Q('.015')
        H0=(1/(F-1)+1/(C-1)+4/(F+C-2))/dk-48*(1/(C-1)-1/(F-1))
        Y0=4*F*C*beta/(d*d*b0)
        data[int((n-Q('1.42'))*20)].append((n,1-1/C,1-1/F,H0,Y0))
    def cost(D):
        # Use the catalogue minima of S/beta and of -beta/S^2.
        L=b0+(b0+eps/D)*T/D
        assert 1/L>b0/s0**2
        return 4*(1-b0)*(s0/b0)**2*(1/L-b0/s0**2)/T
    guard=cost(Q(11));steps=int(bins);hits=Counter();worst={}
    remain=[];details=[]
    def close(group,ratio,key,a,sgn):
        hits[group]+=1
        if group not in worst or ratio<worst[group][0]:
            worst[group]=(ratio,key,a,sgn)
    for key,lst in sorted(data.items()):
        n,k,_,H0,Y0=map(min,zip(*lst))
        N,_,K,_,_=map(max,zip(*lst))
        n,k,H0,Y0=map(trim,(n,k,H0,Y0))
        N,K=map(ceil,(N,K))
        details.append([key,len(lst),*[float(q) for q in (n,N,k,K,H0,Y0)]])
        for sg in (-1,1):
            for a in range(48*steps):
                x=Q(a,steps);X=Q(a+1,steps)
                left,right=(1+x*k,1+X*K)if sg==1 else (x*k-1,X*K-1)
                H=trim((1-Q('.015')*X)/max(abs(left),abs(right)))
                R=R0*H
                crit=guard*H0*R/X
                if crit>1:
                    close('aperture',crit,key,x,sg);continue
                if left<=0 or x<=1:
                    remain.append([key,sg,a,'denominator']);continue
                top,bottom=(x*(1-K)-1,X*(1-k)-1)if sg==1 else (1+x*(1-K),1+X*(1-k))
                v=[m/d for m in [top,bottom]for d in [left,right]]
                amin,amax=trim(min(v)),ceil(max(v))
                M=max(abs(amin),abs(amax))
                pm=min(Q(1),ceil(N/(x-1)))
                u=min(Q(1),ceil(pm*M))
                eta=ceil((1-1/N**2)/(lo(1-u**2/N**2)+lo(1-u**2)/N))
                ci=lo(1-(pm/n)**2);ce=lo(1-u**2*eta**2)
                # sin(theta)/p = cos(eta)/n - a * delta/n * cos(xi)
                # a = t*c1-1 is signed. eta variable here bounds delta/n.
                k0,k1=1-1/n,1-1/N
                sec1=1/n-max(Q(0),amin)*k0*ci-min(Q(0),amin)*eta
                sec2=max(Q(0),amax)*eta+min(Q(0),amax)*k0*ci-ce/N
                upper=ceil(max(sec1,sec2))
                if upper*pm<sa:
                    close('angle',sa/(upper*pm),key,x,sg);continue
                err=ceil((1-ce)/n+M*max(eta-k0,k1*(1-ci)))
                # Bound |h*p| directly via both expressions. The lower
                # bound H for |h| must not be used as an upper bound.
                prod=trim(H*sa/min(upper,H+err))
                D=max(Q(11),trim(Y0*R0*prod/(X*Q('1.203'))-eps))
                crit=cost(D)*H0*R/X
                if crit>1:
                    close('rear',crit,key,x,sg);continue
                remain.append([key,sg,a,float(crit)])
    out=dict(groups=details,spectra=len(unique),width=1/steps,domain=[0,48],counts=dict(hits),
        extrema={key:[float(c),i,float(x),sgn]for key,(c,i,x,sgn)in worst.items()},open=remain[:10],open_count=len(remain),
        elapsed=time.monotonic()-tic)
    assert sum(hits.values())+len(remain)==2*48*steps*len(data)
    print({k:v for k,v in out.items()if k!='groups'},flush=True)
    Path('runs/'+tag+'.json').write_text(json.dumps(out,indent=1)+'\n')
    assert not remain
if __name__=='__main__':run(*sys.argv[1:])
