"""Real-glass domain ablation for the 5-component Schur graph at w6blank2."""
import argparse
from pathlib import Path
from w6tree import Tree,Border,arrayint,cp,host,read,save,ident,F,META,SENS,pulse

class Domain(Tree):
    def diversify(self,offers):
        # Retain the first three pilot-ranked tuples. Give subsequent
        # starts to the earliest remaining tuple at Hamming distance >=2
        # from each selected one, falling back to the original order.
        pool=offers['pilot']
        if not pool:
            offers['explore']=[]
            return []
        ids=arrayint([[self.labels.index(k) for k in row['glass']] for row in pool])
        dist=cp.sum(ids[:,None,:]!=ids[None,:,:],axis=2)
        order=cp.arange(len(pool),dtype=cp.int32)
        chosen=cp.zeros(len(pool),dtype=cp.bool_)
        picks=[]
        for pos in range(min(5,len(pool))):
            near=cp.any((dist<2)&chosen[None,:],axis=1)
            score=order+chosen*100+near*(20 if pos>=3 else 0)
            j=cp.argmin(score)
            chosen[j]=True
            picks.append(j)
        ix=host(cp.stack(picks))
        offers['explore']=[pool[i] for i in ix]
        return ix

    def __init__(self,raw,a):
        Border.__init__(self,raw,a,('w6tree.cuh','w6h7.cuh'))
        self.slots=arrayint(a.slots)-1
    def domains(self,features,max_dim):
        pitch=self.n+1
        idx=cp.empty((5,pitch),cp.int32)
        packet=cp.empty((5,pitch,F))
        dim=cp.empty(5,cp.int32)
        backup_count=cp.empty(5,cp.int32)
        cap=min(max_dim,1+self.cfg.neighbors)
        self.K('whPack',(5,),1,self.n,self.slots,features,self.labels.index(self.glass[2]),
               self.cfg.cutoff,cap,self.priority,self.backup,idx,packet,dim,backup_count)
        pulse()
        if not (dim==cap).all().item():raise ArithmeticError(('domain quota',cap,host(dim)))
        self.chosen=idx[:,:cap].copy()
        self.backup_count=host(backup_count)
        return packet,idx,dim

def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    src=read(a.prior)
    pack=src['tasks']['w']
    raw=read(a.matrix)
    if raw['params']['source']!='runs/w6blank2.best.json':raise ValueError('anchor')
    e=Domain(raw,a)
    if e.labels!=pack['names'] or [e.glass]!=pack['ids']:raise ValueError('catalogue mismatch')
    doc=dict(params=vars(a),device=ident(),official=False,base=raw['params']['source'],
             catalogue=e.labels,fields=META+SENS,arms={},prior_job=src['job'],
             screen_desc='total negative crossing negative_held ray_ok approx_feasible proxy_better both')
    H,_,doc['check']=e.model(raw,a.compare)
    save(a.out,doc)
    e.backup=arrayint(pack['ranked']['physical'])
    for name in ('physical','hybrid'):
        e.priority=arrayint(pack['ranked'][name])
        if e.priority.shape!=(4,8,96):raise ValueError('priority layout')
        doc['arms'][name]=e.search(H,name)
        doc['arms'][name]['pilot_indices']=e.diversify(doc['arms'][name]['offers'])
        doc['arms'][name]['domains']=host(e.chosen)
        doc['arms'][name]['physical_fill_count']=e.backup_count
        save(a.out,doc)
    A,B=(arrayint(doc['arms'][k]['domains'])[:,1:] for k in ('physical','hybrid'))
    doc['overlap']=host(cp.sum(cp.any(A[:,:,None]==B[:,None,:],axis=2),axis=1))
    trials=[doc['arms'][k]['offers']['explore'] for k in ('physical','hybrid')]
    if all(trials):
        left,right=[arrayint([[e.labels.index(t) for t in row['glass']] for row in arm]) for arm in trials]
        doc['interarm_hamming']=host(cp.sum(left[:,None,:]!=right[None,:,:],axis=2))
    print('paired catalog overlap',doc['overlap'],flush=True)
    save(a.out,doc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--prior',default='runs/w6h7prior3.json')
    p.add_argument('--out',required=True)
    p.add_argument('--neighbors',type=int,default=20,choices=range(6,65))
    p.add_argument('--min-changes',type=int,default=2,choices=range(1,6))
    p.add_argument('--max-changes',type=int,default=5,choices=range(1,6))
    p.add_argument('--prices',type=float,nargs='+',default=[3.e-6,7.e-5,1.e-3])
    p.add_argument('--width',type=int,default=48)
    p.add_argument('--sweeps',type=int,default=8)
    p.set_defaults(order=[7,9,6,8],rim=16,slots=[7,5,4,6,2],matrix='runs/w6morse2.json',
        compare='runs/w6morse3.json',damping=0.,portion=1.,fix=3,take=10,cutoff=1.25)
    main(p.parse_args())
