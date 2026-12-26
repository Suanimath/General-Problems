"""DG08 independent quadrature audit on the 178 previously reconstructed rows."""
from lattice_fit import expand
from quality_dg import point
from dgopt import *
import csv
@lru_cache(40)
def samples(name='6a',rim=5):
    if name[0]=='k':return rule(int(name[1:]),False,rim)
    k=int(name[0])
    rec=read(DATA/f'DG08/order_{k}.json')['rows'][ord(name[1])-ord('a')]
    p,w=expand(rec)
    return Rule(k,False,rim,custom=(p,w))
def assess(z,rule):
    X,H,meta=rule.real(z,True)
    R,D=rule.channels(X);T,P=rule.polychromatic(X)
    return R.T@R,T.T@T,H[:,0],D['pure'],max(P['poly_um'])
def relative(x,y):return float(np.linalg.norm(x-y)/np.linalg.norm(y))
def error(x,y):
    G,C,h,F,w=x
    A,B,d,F0,w0=y
    return dict(F=abs(F/F0-1.),max_poly=abs(w/w0-1.),height_mm=max(abs(h-d)),
          grad=relative(G[1:,0],A[1:,0]),normal=relative(G[1:,1:],A[1:,1:]),color_grad=relative(C[1:,0],B[1:,0]))
def run():
    out=DATA/'DG08';guard=Guard(out)
    sources=['DG02','DG03','DG04','DG05','DG06']
    names=['k3','k5','k6']+[str(k)+s for k in [4,5,6,7] for s in ['a','b','c']]
    t=perf_counter();s=process_time()
    for i,src in enumerate(sources):
        path=out/f'check_{src}.csv'
        if path.exists():continue
        rows=[]
        for key,x in read(DATA/src/'candidates.json').items():
            z,g=point(x)
            truth=assess(z,samples('k0',17))
            require(abs(truth[3]-read(DATA/src/f'author/{key}.json')['terms']['rms2'])<1.e-12,'inconsistent reference')
            for a in names:
                e=samples(a,9 if a.startswith('k') else 5)
                test=assess(z,e)
                rows.append(dict(method=a,prescription=key,packet=e.packet,**error(test,truth)))
            guard.tick(i,len(sources))
        with path.with_suffix('.tmp').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
        path.with_suffix('.tmp').replace(path)
        guard.tick(i+1,len(sources))
    rows=[x for src in sources for x in csv.DictReader((out/f'check_{src}.csv').open())]
    table={}
    for name in names:
        sel=[x for x in rows if x['method']==name]
        assert len(sel)==178
        rep={k:np.quantile([float(x[k]) for x in sel],[.5,.95,1.]) for k in list(sel[0])[3:]}
        table[name]=dict(count=len(sel),packet=int(sel[0]['packet']),**rep)
        print(name,sel[0]['packet'],*['%.3g'%t for t in [rep['F'][0],rep['F'][2],rep['max_poly'][2],rep['height_mm'][2],rep['grad'][2]]])
    save(out/'audit.json',dict(table=table,quantiles=[.5,.95,1.],cpu_last=process_time()-s,wall_last=perf_counter()-t))
if __name__=='__main__':run()
