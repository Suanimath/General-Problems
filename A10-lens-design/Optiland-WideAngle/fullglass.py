"""Match the 128-pupil screen for all final-glass choices without a proxy cut."""
from lastglass import *
from scipy.stats import spearmanr


def all_choices(src):
    trial,I = initialize(src)
    assert np.array_equal(I[:,7],indices)
    z0,i0 = load(src)
    tag = 'all'+src
    assert len(set(I[:,7])) == 1485
    print(src,'starts',len(I),'slot',MODE,'efl',gpu.efl,'fno',gpu.fnum)
    a,b,c=[],[],[]
    # The two original nonlinear stages and their effort caps are now applied
    # to every material. No pre-elimination on a coarse merit function.
    for s in range(0,len(I),300):
        m=I[s:s+300]
        z=search.tune(trial[s:s+300],m,[(1,.017,29,3),(1,.08,28,3)],False)
        proxy=search.rank(z,m,2,.075,4)
        y=search.tune(z,m,[(2,.1,68,3),(3,.86,63,4)],False)
        final=search.rank(y,m)
        a.append(y); b.append(proxy); c.append(final)
        print('batch',s,len(y),'post-fit median',np.nanmedian(final))
    Z=np.concatenate(a)
    initial=np.concatenate(b)
    proxy=np.concatenate(c)
    assert np.isfinite(Z).all()
    np.savez('models/'+tag+'.npz',z=Z,I=I,c=proxy,approx=initial,slot=MODE,efl=gpu.efl,fno=gpu.fnum)
    rerank(tag,128)
    path=Path('runs/'+tag+'_loss_power_128.json')
    data=json.loads(path.read_bytes())
    scores=np.full(len(I),np.inf)
    for v,k,t in data['rows']:
        scores[k]=v
    before=set(np.load('models/last'+src+'.npz')['I'][:,7].tolist())
    finite=np.isfinite(scores)&np.isfinite(proxy)
    valid=np.flatnonzero(finite)
    best=valid[np.argsort(scores[valid])]
    orig=int(np.flatnonzero(I[:,7]==i0[7])[0])
    covered=sum(j in before for j in I[best[:20],7])
    stats=dict(start=src,degree_of_freedom='last element glass',
        profiles=len(I),finite=int(len(best)),prior_top256_coverage_of_best20=int(covered),
        proxy_spearman=float(spearmanr(proxy[valid],scores[valid]).statistic),
        anchor=dict(position=orig,glass=names[i0[7]],retained_in_prior=bool(i0[7] in before),
                    pre_rank=int(np.sum(initial<initial[orig])+1),post_rank=int(np.sum(proxy<proxy[orig])+1),
                    pupil_rank=int(np.sum(scores<scores[orig])+1),pupil_score=float(scores[orig])),
        best=[])
    for j in best[:32]:
        stats['best'].append(dict(index=int(j),glass=names[I[j,7]],score=float(scores[j]),
                     pre_rank=int(np.sum(initial<initial[j])+1),post_rank=int(np.sum(proxy<proxy[j])+1),
                     retained_in_prior=bool(I[j,7] in before)))
    print('screen',src,len(valid),covered,stats['anchor'],stats['best'][0])
    Path('runs/'+tag+'_assessment.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'dtype',cp.float64)
    for label in sys.argv[1:]:
        all_choices(label)

