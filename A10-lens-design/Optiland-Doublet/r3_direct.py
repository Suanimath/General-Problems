"""Direct selection control: trust the analytic top eight. No dense rerank.
A companion arm takes the ranking after the common k=8 quick check.
Both groups of eight candidates are optimized with the same CUDA calls.
"""
from r3_benchmark import *


def run():
    starts=[];info=[]
    for tag in TAGS:
        data=json.loads(Path('runs/'+tag+'.json').read_text())
        k=data['key']
        z,p,order,prior=propose(k)
        exact=np.load('models/'+tag+'_seeds.npz')
        groups=[('Schur',z,p),('fourth',exact['z'],exact['i'])]
        for label,z,p in groups:
            n=len(z)
            f=cp.full(n,10,dtype=cp.int32)
            pace(cp)
            raw=cp.sqrt(merit(grids(cp.asarray(z),cp.asarray(G[p]),f,8,EPS)[:,0],.09)).get()*1.e3
            for mode,a in [('analytic',np.arange(8)),('real',np.argsort(raw,kind='stable')[:8])]:
                starts.append((z[a].copy(),p[a].copy()))
                info.append(dict(key=k,model=label,selection=mode,proxy=float(raw[a[0]])))
    z,i=map(np.concatenate,zip(*starts));s=np.full(len(i),10,dtype=np.int32)
    x,c=optimize(z,i,s,STEPS,eps=EPS,ret=True)
    raw=x[:,8].copy()
    x[:,8]=FIXED_F-100.
    pace(cp)
    q=grids(cp.asarray(x),cp.asarray(G[i]),cp.asarray(s),5,0.)[:,0]
    dense=cp.sqrt(merit(q,50.)).get()*1.e3
    pc=cp.sqrt((q[:,:-17]**2).sum(axis=1)).get()*1.e3
    hit=np.max(q[:,-17:].get(),axis=1)
    for j,row in enumerate(info):
        a=j*8;w=a+int(np.argmin(dense[a:a+8]))
        row.update(index=w,rank=w-a+1,pair=[names[t]for t in i[w]],gpu_rms=float(pc[w]),
            proxy_merit=float(dense[w]),violation=float(hit[w]),raw_efl=float(100.+raw[w]))
        print(row['key'],row['model'],row['selection'],row['pair'],row['rank'],row['gpu_rms'])
    np.savez_compressed('models/r3direct.npz',z=x,s=s,i=i,start=z,raw_efl=raw,dense=dense)
    Path('runs/r3direct.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':run()
