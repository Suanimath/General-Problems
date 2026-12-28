"""Independent checks of the sextic proposer. CPU: exact QQ polynomials.
GPU: batched binary64 construction and Rolle subdivision on a bounded interval.
"""
from pathlib import Path
import numpy as np,json,sys
BND=48.


def gpu():
    import cupy as cp
    from duty import pace
    test=cp.RawModule(code=Path('r3_sextic.cu').read_text(),
        options=('--std=c++17','--prec-div=true','--prec-sqrt=true')).get_function('test6')
    fixtures=json.loads(Path('runs/r3targets.json').read_text())['fixtures']
    cases=[]
    for v in fixtures:
        head=v['indices']+v['momenta'][::2]
        cases.extend([head+sum(v['targets'],[]),head+[0.]*4])
    rng=np.random.default_rng(11234)
    N=20000
    r=rng.uniform([1.44,1.43,.25,-1.3,-3.,-.06,-1.,-.06,-.6],
                  [2.15,2.17,2.65,1.3,2.,.06,.4,.06,.6],(N,9))
    r[:1000,3]=0.
    r[500:1500,4]=0.
    r[1500:10000,5:]=0.
    inputs=np.vstack((cases,r))
    B=len(inputs)
    out=[]
    for j in range(0,B,2048):
        v=cp.asarray(inputs[j:j+2048]);n=len(v)
        coef=cp.empty((n,7));num=cp.empty(n,dtype=cp.int32);roots=cp.zeros((n,6,16))
        pace(cp)
        test(((n+63)//64,),(64,),(v,np.int32(n),np.float64(BND),coef,num,roots))
        out.append([x.get()for x in (coef,num,roots)])
    coef,num,roots=map(np.concatenate,zip(*out))
    assert 0<=num.min() and num.max()<=6
    print('root counts',np.bincount(num))
    np.savez_compressed('runs/r3sextic_probe.npz',inputs=inputs,coef=coef,num=num,roots=roots)


def cpu():
    from r3_regular import regular,Q,sp
    data=np.load('runs/r3sextic_probe.npz')
    u,c,n,w=[data[k]for k in ('inputs','coef','num','roots')]
    sym=sp.symbols('y')
    fixtures=json.loads(Path('runs/r3targets.json').read_text())['fixtures']
    crit=[];tested=[];bad=[];bound=[]
    # Compare to the exact rational polynomial of the GPU input, not its
    # unrounded source. This covers the two interior collimation limits.
    indices=np.r_[np.arange(2*len(fixtures)),np.arange(2*len(fixtures),len(n),221)]
    for j in indices:
        q=list(map(Q,u[j]))
        p=sp.Poly(regular(*q[:4],sym,q[4],tuple(q[5:7]),tuple(q[7:]))[0],sym,domain='QQ')
        coeff=np.array([float(p.nth(k))for k in range(7)])
        err=np.max(abs(c[j]-coeff))/np.max(abs(coeff))
        boxes=sp.polys.polytools.intervals(p,eps=sp.Rational(1,10**16))
        sol=[float((a+b)/2) for ((a,b),mult)in boxes if max(abs(a),abs(b))<BND]
        observed=w[j,:n[j],0]
        delta=(float(np.max(abs(observed-sol)/(1.+np.abs(sol)),initial=0.))if len(sol)==n[j]else None)
        bound.append((err,delta))
        if delta is None or delta>1.e-6:bad.append(int(j))
        if j<2*len(fixtures) and j%2==0:
            fx=fixtures[j//2]
            pos=int(np.argmin(abs(observed-fx['momenta'][1])))
            selected=w[j,pos]
            crit.append(dict(key=fx['key'],root_err=float(abs(selected[0]-fx['momenta'][1])),
                height_err=float(np.max(abs(selected[1:4]-fx['height']))),target_err=float(max(abs(selected[11:15]))),
                nonsingular=bool(selected[15]),all_signed_roots=int(n[j])))
        tested.append(int(j))
    print('rational polynomials',len(bound),'discrepancies',bad)
    print('maximum errors',np.max([e[0]for e in bound]),max((e[1]or 0.)for e in bound))
    # Additional diagnostic, not a proof: dense companion matrix eigensolver.
    skip=2*len(fixtures)
    fails=[];diff=[];samples=0
    for j in range(skip,len(n)):
        r=np.polynomial.polynomial.polyroots(c[j])
        pick=r.real[(abs(r.imag)<1.e-8)&(abs(r.real)<BND)]
        d=w[j,:n[j],0]
        samples+=1
        if len(pick)!=len(d):fails.append(j);continue
        diff.append(np.max(abs(d-pick)/(1.+abs(pick)),initial=0.))
    q=dict(physical=crit,tests=tested,exact_mismatch=bad,
            coefficient_error=max(e[0] for e in bound),max_root_error=max((e[1]or 0.)for e in bound),
            companion_total=samples,companion_different_count=fails,companion_max_error=max(diff))
    print('fixtures',[(x['key'],x['height_err'])for x in crit if x['height_err']>1.e-7])
    print('companion',len(fails),max(diff))
    Path('runs/r3sextic.json').write_text(json.dumps(q,indent=2)+'\n')


if __name__=='__main__':
    if sys.argv[1]=='gpu':gpu()
    else:cpu()
