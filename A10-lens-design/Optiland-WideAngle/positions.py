"""All 1,485 glasses with measured finite positive bulk attenuation, one position at a time.

Coarse ray-loss ranking does not eliminate any trial. Eight angular/colour
correlations on the 128-wide pupil are calculated after the same geometry
iteration caps for each profile. This controlled local experiment is neither
an exhaustive geometry search nor the source of competition scores.
"""
from flux_exchange import *
from scipy.stats import spearmanr
import csv

def search_position(slot, ref='mix2'):
    assert 0 <= slot < 8
    src = 'pos'+str(slot+1)
    z,i = load(ref)
    x,anchor,T,Q = profile(2.4e-4,'anchor_jac')
    assert np.array_equal(anchor,i)
    anchor_pos = int(np.flatnonzero(indices==i[slot])[0])
    family = np.tile(i,(len(indices),1))
    family[:,slot] = indices
    step = (coords[indices]-coords[i[slot]]) @ T[:,slot*3:slot*3+3].T
    factor = np.minimum(1.,1.5/np.maximum(np.abs(step).max(1),.01))
    trial = transfer(x[None,:33]+step*factor[:,None],np.full_like(G[family],1.65),G[family])
    assert np.max(abs(trial[anchor_pos]-z)) < 1e-9
    print('starting',src,len(indices),'source',names[i[slot]],'slot',MODE,'efl',gpu.efl,'fno',gpu.fnum)
    rows=[]
    for j in range(0,len(family),300):
        g=family[j:j+300]
        w=search.tune(trial[j:j+300],g,[(1,.017,29,3),(1,.08,28,3)])
        u=search.rank(w,g,2,.075,4)
        v=search.tune(w,g,[(2,.1,68,3),(3,.86,63,4)])
        c=search.rank(v,g)
        l=[]
        for t in range(0,len(g),10):
            m,contrasts=screen.measure(v[t:t+10],g[t:t+10],MODE,gpu.efl,gpu.fnum,128)
            l.extend(m.tolist())
        rows.append((v,u,c,np.array(l)))
        ok=np.isfinite(l)
        print(src,j,len(g),ok.sum(),'finite',np.min(np.asarray(l)[ok]) if ok.any() else None)
    Z,pre,proxy,scores = [np.concatenate(group) for group in zip(*rows)]
    assert len(scores) == 1485
    np.savez('models/'+src+'.npz',z=Z,I=family,c=proxy,approx=pre,screen=scores,slot=MODE,efl=gpu.efl,fno=gpu.fnum)
    # The 128 grid does not itself validate mechanical constraints. Preserve
    # every outcome, report optical and constraint-limited ranks separately.
    good=np.isfinite(scores)&np.isfinite(proxy)&np.isfinite(pre)
    bounded=good & (proxy <= 1.05*proxy[anchor_pos])
    valid=np.flatnonzero(bounded)
    best=valid[np.argsort(scores[valid])]
    assert anchor_pos in best
    with open('runs/'+src+'_profiles.csv','w',newline='') as h:
        writer=csv.writer(h)
        writer.writerow(['row','glass','pre_proxy','post_proxy','score_128','finite','proxy_within_5pct'])
        writer.writerows((r,names[g],pre[r],proxy[r],scores[r] if good[r] else '',int(good[r]),int(bounded[r])) for r,g in enumerate(indices))
    old=set(np.argsort(pre)[:256])
    def rankdata(k):
        return dict(index=int(k),glass=names[indices[k]],score=float(scores[k]),
                pre_rank=int(1+np.sum(pre<pre[k])),post_rank=int(1+np.sum(proxy<proxy[k])),
                pupil_rank=int(1+np.sum(scores[good]<scores[k])),matched_rank=int(1+np.sum(scores[bounded]<scores[k])))
    stats=dict(slot=slot+1,source=ref,profiles=len(family),finite=int(good.sum()),
        within_proxy_window=int(bounded.sum()),early_top256_coverage_of_20=int(sum(k in old for k in best[:20])),
        pre_spearman=float(spearmanr(pre[good],scores[good]).statistic),
        post_spearman=float(spearmanr(proxy[good],scores[good]).statistic),
        anchor=rankdata(anchor_pos),best=[rankdata(k) for k in best[:24]],
        absolute_best=rankdata(np.flatnonzero(good)[np.argmin(scores[good])]))
    Path('runs/'+src+'_assessment.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
    print('summary',src,stats['finite'],stats['within_proxy_window'],stats['anchor'],stats['best'][0],flush=True)


if __name__=='__main__':
    print('device',cp.cuda.runtime.getDeviceProperties(0)['name'],'dtype',cp.float64)
    for s in sys.argv[1:]:
        search_position(int(s)-1)

