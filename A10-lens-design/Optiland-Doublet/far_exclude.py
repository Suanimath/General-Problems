"""Rational side conditions for the no-crossover theorem in FAR.md.

All comparisons below use rationals. The only trigonometric constants
are enclosed once with rational Taylor estimates, independently of libm.
"""
from far_exact import *

def reference_constants():
    # 3.141 < pi < 3.142 follows, for example, by Machin's identity.
    def atan(x):
        y=sum((-1)**j*x**(2*j+1)/(2*j+1) for j in range(8))
        return y,y+x**17/17
    a,b=atan(Q(1,5));c,d=atan(Q(1,239))
    pi0=16*a-4*d;pi1=16*b-4*c
    assert Q('3.141')<pi0<pi1<Q('3.142')
    sl,sh=Q('.052'),Q('.053')
    assert sl<pi0/60-(pi1/60)**3/6<pi1/60<sh
    nmin=Q('1.42');nmax=Q('2.21')
    rows=[]
    for idx in unique:
        nf,nd,nc=map(Q,G[idx])
        dc=(nc-1)/(nf-nc);kappa=nf*dc
        shift=(nd-nc)/(nf-nc)
        ratio=(nf-1)/(nc-1)*(nf-nd)*nc/((nd-nc)*nf)
        assert nmin<nc<nd<nf<nmax and 16<dc<98 and kappa>32
        assert Q('.1')<shift<Q('.5') and 0<ratio<3
        assert nd*nc/(nd-nc)>1+1/sl
        rows.append([nc,nf,dc,kappa,shift,ratio,nd*nc/(nd-nc)])
    def asfloat(x):return list(map(float,x))
    # Constants used in the inequalities, taking no rounding credit.
    assert 1+(nmax-1)/nmax+(nmax-1)/sl<25
    assert nmax/(1+(nmax-1)/sl)>Q('.09')
    assert 1/(Q('.09')*16*nmin)<Q('.5')
    assert (1-(sh/(nmin-1))**2)*Q('1.009')**2>1
    assert 1-(25/nmin-1)*Q('.009')>Q('.85')
    assert Q('.85')*sl*23>1
    assert Q('.1')*98/50<Q('.2')
    assert nmax*Q('1.2')<Q('2.66') and 33-Q('2.66')>30
    assert (nmax-1)/(1-Q('2.66')/33)<Q('1.32')
    assert Q(33,9)*(30*33-1)/Q('2.66')>Q('1.32')*(1+23*25)
    # Divide the second contradiction by a_C before checking the
    # worst case a_C=0.09, A_C=2.
    assert 16*(510*Q('.09')-2)/(Q('2.66')*2)>Q('1.32')*2*(1/Q('.09')+23)
    assert (nmax-1)*(1+1/sl)<25 and Q('.4')/16<Q(1,25)
    return dict(catalogue=len(unique),names=['n_C','n_F','D_C','n_F D_C','S','flip_ratio','n_d n_C/(n_d-n_C)'],
             lower=asfloat(map(min,zip(*rows))),upper=asfloat(map(max,zip(*rows))),
             angular_sine_enclosure=[float(sl),float(sh)],rational_checks='passed')

def examine():
    proof=reference_constants();print(proof)
    rows=[]
    for path in sorted(Path('models').glob('*.report.json')):
        doc=json.loads(path.read_text())
        if not doc.get('eligible') or not doc.get('official'):continue
        j=doc['prescription']['stop_surface']
        lens,rear=doc['geometry']['elements']
        if j>lens['front_surface']:continue
        if lens['back_surface']==rear['front_surface']:continue
        n,m=[list(map(Q,j['refractive_indices_FdC']))for j in (lens,rear)]
        if (n[1]-1)/(n[0]-n[2])>=(m[1]-1)/(m[0]-m[2]):continue
        r=cert(path)
        hyp=(r['F_C']>0 and r['F_F']>0 and r['B_F']>=50 and .04<=r['A_C']<=2)
        if hyp:
            assert r['W']>0 and r['p_C']<0 and r['p_F']<0 and r['q']<1
            assert r['a_F']>0 and r['b_F']>=r['a_F'] and r['q']*r['b_F']<r['a_F']
        rows.append(dict(name=r['name'],in_domain=hyp,A_C=r['A_C'],B_F=r['B_F'],
                  W=r['W'],q_C=r['q'],a_F=r['a_F'],b_F=r['b_F'],p_C=r['p_C'],p_F=r['p_F']))
    proof.update(eligible_negative_front=len(rows),inside=sum(r['in_domain']for r in rows),
                 confirmed=rows)
    print('negative first, front stop',len(rows),'in domain',proof['inside'],flush=True)
    Path('runs/far_exclude.json').write_text(json.dumps(proof,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':examine()
