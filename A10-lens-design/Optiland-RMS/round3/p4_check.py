"""Retrace a finalist of an equal-budget comparison at higher angular order."""
from p4_ablation import *
from q4_tune import tune

def run(source,fil,addr='best'):
    d=dict(np.load('models/'+source+'.npz'))
    bank=dict(np.load('models/'+str(d['source'])+'.npz'))
    p=get(str(bank['source']))
    j=int(np.argmin(d['stages'][:,-1])) if addr=='best'else int(addr)
    idx,arm=d['jobs'][j];I=bank['I'][idx]
    x=d['x'][j].copy();cfg=p['cfg'].copy()
    scores=[]
    for k,w,n in [(7,8.,65),(13,100.,48),(14,650.,28),(14,3000.,22)]:
        fn=CPU(cfg,k);x,s=tune(x,fn,w=w,steps=n,it=4)
        z=unpack_fixed(x,I)
        scores.append([k,s,*measure(z,I,cfg,14)])
    print(desc(I),scores,flush=True)
    assert scores[-1][3]>-1.e-6
    cfg.update(z=z.tolist(),ids=desc(I),proxy_um=scores[-1][2],grid=14,margin=scores[-1][3])
    file=Path('models/'+fil+'.json')
    if file.exists():assert read(file)==cfg
    else:save(file,cfg)
    save('runs/'+fil+'_check.json',dict(source=source,arm=int(arm),index=int(idx),stages=scores))
if __name__=='__main__':run(*sys.argv[1:])

