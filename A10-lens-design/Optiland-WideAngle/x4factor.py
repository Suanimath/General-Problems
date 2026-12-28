"""Decompose ray-direction bandwidth, amplitude and phase at fixed geometry.
Aperture, common reference sphere, frequency lag and registrations use the
actual rays. The uniform and phase-free controls are diagnostics only.
"""
from optical import *
from audit import fixed
from x4path import grey,alpha
import itertools

def split(key,N=256):
    assert key.startswith(('x4','s4'))
    doc=json.load(open('models/'+key+'.report.json'))
    assert doc['eligible']and doc['official']
    s,j,R=fixed(doc);I=load(key)[1]
    positions=np.flatnonzero(np.max(abs(G[I]-G[grey]),axis=1)<1.e-14)
    symbols={a:names.index('MISC:Rubin-'+t)for a,t in [('c','clear'),('l','lowiron'),('g','grey'),('b','bronze'),('v','green')]}
    lookup={v:k for k,v in symbols.items()}
    assert positions.tolist()in ([2],[2,7])
    assert all(np.array_equal(G[v],G[grey])for v in symbols.values())
    active=''.join(lookup[I[a]]for a in positions)
    states=[''.join(t)for t in itertools.product(symbols,repeat=len(positions))]
    rows=np.flatnonzero(s[:,3]!=1.)[positions]
    allstates=['uniform']+states
    mtf0={k:np.zeros((4,2),complex)for k in allstates}
    upper={k:np.zeros((4,2))for k in allstates}
    exposure={k:np.zeros((4,3))for k in allstates}
    def put(U):
        P=np.zeros((N,N),U.dtype);P[mask]=U;return P
    pix,mask=pixels(N);P=np.vstack(([[0,0],[0,1],[0,-1],[1,0],[-1,0]],pix))
    sphere=para(s,j)[-1]
    for u,t in enumerate((0.,10.,20.,30.)):
        for w in (1,0,2):
            r=beam(s,j,R,t,w,P)
            if w==1:Y=r[0,1]
            phase=np.exp(2j*np.pi*path(r[5:],r[0],sphere)/wl[w])
            A=r[5:,5];vals=[]
            for k in rows:
                ref=s.copy();ref[k,5:8]=0.
                z=beam(ref,j,R,t,w,pix)
                assert np.array_equal(z[:,:5],r[5:,:5])
                vals.append(-2.*np.log(A/z[:,5])/s[k,5+w])
            L=np.asarray(vals);assert L.min()>0
            gauges={'uniform':np.ones_like(A)}
            for state in states:
                d=np.array([alpha[symbols[q],w]for q in state])-s[rows,5+w]
                gauges[state]=A*np.exp(-.5*(d@L))
            assert np.max(abs(gauges[active]-A))<1.e-13
            for k,B in gauges.items():
                pupil=put(B*phase);power=put(B);exposure[k][u,w]=np.mean(B**2)
                for orient,du in enumerate((r[1,3]-r[2,3],r[3,2]-r[4,2])):
                    lag=20.*wl[w]*(N-1)/abs(du)
                    m=correlate(pupil,orient,lag)
                    if du>0:m=m.conjugate()
                    shift=np.exp(-40j*np.pi*(r[0,1]-Y))if orient==0 else 1.
                    mtf0[k][u,orient]+=m*shift/3.
                    upper[k][u,orient]+=float(correlate(power,orient,lag).real)/3.
    result={}
    for q in allstates:
        M=np.abs(mtf0[q]);U=upper[q]
        assert np.min(U-M)>-1.e-11
        score=np.mean((1.-M)**2);ideal=np.mean((1.-U)**2)
        result[q]=dict(score=score,phase_free_floor=ideal,phase_cost=score-ideal,T_min=exposure[q].min(),
              transfer=M.tolist(),phase_free=U.tolist(),transmission=exposure[q].tolist())
    ref=np.array([doc['mtf'][k]for k in ('tangential','sagittal')]).T
    delta=float(np.max(abs(np.asarray(result[active]['transfer'])-ref)))
    assert delta<1.e-8 and abs(result[active]['score']-doc['score'])<1.e-10
    data=dict(src=key,source_score=doc['score'],N=N,active=active,positions=(positions+1).tolist(),max_error=delta,
        symbols={k:names[v]for k,v in symbols.items()},controls='uniform and phase-free are diagnostics without a contest grade',states=result)
    Path('runs/'+key+'_factor.json').write_text(json.dumps(data,indent=1)+'\n')
    print(key,active,[(q,round(z['score'],8),round(z['T_min'],4))for q,z in result.items()],flush=True)
if __name__=='__main__':
    for key in sys.argv[1:]:split(key)

