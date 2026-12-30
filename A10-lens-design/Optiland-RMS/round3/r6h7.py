"""Equal-domain glass selection for f4n5. Same optical metric in both arms."""
from pathlib import Path
import argparse
from o6host import cp,pulse
from r6gpu_search import read,down
import r6tree
import r6lag

def planner(opt,base,g,use,a):
    pre=read(a.prior)
    tab=pre['tasks']['r']
    G=read('glass.json')
    G.update(read('runs/q4_catalog.json')['new'])
    if tab['names']!=list(G) or tab['ids']!=[read('models/f4n5.json')['ids']]:
        raise ValueError('catalogue changed')
    ref=cp.asarray(tab['query'][0],cp.float64)
    if not (cp.abs(base[0,24:42].reshape(6,3)-ref)<1.e-12).all().item():
        raise ValueError('wrong anchor')
    priority=cp.asarray([tab['ranked'][k][0] for k in ('physical','hybrid')],cp.int32)
    if priority.shape!=(2,6,96):raise ValueError('prior layout')
    origin=cp.all(g[None,:,:]==ref[:,None,:],axis=2)&(use[None,:]!=0)
    if not (origin.sum(1)==1).all().item():raise ValueError('nonunique anchor')
    idx=cp.argmax(origin,axis=1).astype(cp.int32)
    domains=[]
    def limited(arm,small,v,anchor,cat,legal,order,ids,d,dims):
        n=5 if small else a.neighbors
        keys=cp.concatenate((idx[:,None],priority[arm,:,:n]),axis=1)[order]
        if not (legal[keys]!=0).all().item():raise ValueError('illegal or duplicate spectrum')
        ids[:,:n+1]=keys
        d[:,:n+1,:]=cat[keys]-v[0,24:42].reshape(6,3)[order,None,:]
        dims[:]=n+1
        if not small:domains.append(down(keys))
        pulse()
    z,record=r6tree.search(opt,base,g,use,a,limited)
    record.update(prior_job=pre['job'],domains=domains,
        summary='Same physical Q, cardinality, node and trace quotas. Only the admissible material domains change.')
    return z,record

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True)
    p.add_argument('--prior',default='../../Optiland-WideAngle/runs/w6h7prior3.json')
    p.add_argument('--neighbors',type=int,default=18,choices=range(5,97))
    p.add_argument('--accept',type=int,default=8,choices=range(4,33))
    p.add_argument('--changes',type=int,default=3,choices=range(1,7))
    p.set_defaults(order=[5,1,3,6,4,2],method=['graph','graph'],node=0,force=0,
        weight=[1.,1.,1.,1.],width=64,high=6,distance=2,sweeps=8,stages=4,
        corrections=4,steps=35,polish=59,keep=4,ridge=.00004,price=.00004,scale=1.3,
        dry=False,radau=True,rule=(5,5,9))
    args=p.parse_args()
    if Path(args.out).exists():raise FileExistsError(args.out)
    r6lag.run(args,planner,('physical','hybrid'))
