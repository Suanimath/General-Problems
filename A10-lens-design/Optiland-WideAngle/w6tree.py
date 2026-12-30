"""Finite five-glass search with lower bounds for a fixed quadratic model.
GPUQ CUDA only. Use w6fit after the graph to reoptimize actual glass on rays.
"""
from pathlib import Path
import argparse,time
from w6border import Border,cp,F,WAD,COLS,SENS,OPTIONS,mat,arrayint,read,save,ident,host,upload,NV,pulse
from o6pair import Graph

META='changes regularized span price'.split()+COLS[4:]
class Tree(Border):
    def __init__(self,raw,a):
        super().__init__(raw,a,('w6tree.cuh',))
        self.slots=arrayint(a.slots)-1
    def domains(self,features,max_dim):
        pitch=self.n+1
        idx=cp.empty((5,pitch),cp.int32);packet=cp.empty((5,pitch,F))
        dim=cp.empty(5,cp.int32)
        self.K('wtPack',(5,),1,self.n,self.slots,features,self.labels.index(self.glass[2]),
               self.cfg.cutoff,max_dim,idx,packet,dim)
        pulse()
        return packet,idx,dim
    def route(self,features,price,control=False,sweeps=None):
        F0,idx,dim=features
        a=self.cfg
        plan=Graph(dim)
        d=plan.D
        self.K('wtCost',((d+127)//128,d,25),128,self.n+1,self.slots,F0,price,*plan.args,plan.u)
        pulse()
        opt=(a.min_changes,a.max_changes)
        if sweeps is None:sweeps=a.sweeps
        dual=plan.diffuse(sweeps,*opt)
        path,energy,rec=plan.search(*opt,a.width if not control else 90)
        rec.update(price=price,dimensions=host(dim),**dual)
        if control:
            count=int(cp.prod(dim,dtype=cp.int64).item())
            buf=cp.empty(count)
            self.K('wtBrute',((count+63)//64,),64,self.n+1,self.slots,F0,price,dim,count,*opt,buf)
            pulse()
            best=cp.min(buf)
            rec.update(complete_rows=count,brute=best.item(),min_delta=(energy[0]-best).item())
            lo=upload([rec['lower']]+rec['dual'])
            if not (cp.all(lo<=best+1.e-10)&(energy[0]>=best-1.e-10)&cp.isfinite(energy[0])).item():
                raise ArithmeticError(('brute-force bound',rec))
        print('graph',rec['dimensions'],price,rec['dual'][-1],rec['lower'],rec['best'],rec['before_next'],flush=True)
        return path,energy,rec
    def convert(self,pack,price,path,energy,center,S,v,R):
        packet,idx,_=pack
        b=len(path);x=cp.empty((b,NV));info=cp.empty((b,WAD))
        tags=cp.empty((b,8),cp.int32);err=cp.empty((b,2))
        self.K('wtSeed',((b+63)//64,),64,self.ref,self.table,self.n+1,self.slots,packet,idx,center,S,
                 self.A,self.c,self.which,self.m,self.mu,v,R,path,b,price,energy,x,info,tags,err)
        pulse()
        if not cp.all(err<1.e-9).item():raise ArithmeticError(('direct reconstruction',host(cp.max(err,axis=0))))
        return x,info,tags,err
    def search(self,H,name):
        a=self.cfg;t=time.monotonic()
        obj,S,center,feats=self.features(H)
        v=upload(obj['gradient']);R=mat(obj['reduced'])
        doc=dict(test={},routes=[],quality={k:obj[k] for k in ('stationarity','reduced_proof')})
        # Tiny domains allow full enumeration without any CPU merit calculations.
        check=self.domains(feats,7)
        for num in [0,a.sweeps]:
            path,energy,test=self.route(check,a.prices[0],True,num)
            _x,_i,_t,e=self.convert(check,a.prices[0],path,energy,center,S,v,R)
            test.update(reconstruction=host(cp.max(e,axis=0)))
            doc['test'][str(num)]=test
        pack=self.domains(feats,self.n+1)
        del check
        cp.get_default_memory_pool().free_all_blocks()
        mats=[]
        for price in a.prices:
            path,en,rec=self.route(pack,price)
            x,info,ix,err=self.convert(pack,price,path,en,center,S,v,R)
            rec.update(closure=host(cp.max(err,axis=0)))
            doc['routes'].append(rec);mats.append((x,info,ix))
        x,info,ix=(cp.concatenate(part,axis=0) for part in zip(*mats))
        n=len(x)
        c0,q0=self.geometry(x);initial=q0.copy()
        for j in range(a.fix):
            self.K('waRecenter',(n,),32,c0,self.which,self.m,self.P,info,q0,x)
            if j+1<a.fix:c0,q0=self.geometry(x)
        actual=cp.empty((n,16))
        for k in range(0,n,96):
            _,_,actual[k:k+96]=self.evaluate(x[k:k+96]);pulse()
        finite=cp.zeros((n,8));rank=cp.full((4,n),1.e80,cp.float64)
        tally=cp.zeros((2,8),cp.int32)
        self.K('waScreen',((n+127)//128,),128,n,info,initial,actual,1.,self.prox,finite,rank,tally)
        choices=cp.full((4,a.take),-1,cp.int32);cnt=cp.zeros(4,cp.int32)
        self.K('wtChoose',(4,),1,n,rank,ix,a.take,choices,cnt)
        pulse(force=True)
        doc.update(screen=host(tally[0]),offers={},elapsed=time.monotonic()-t,
             closure=host(cp.max(cp.abs(info[:,15]))),payload_indices=host(ix),
             by_candidate=host(cp.concatenate((info,finite),axis=1)))
        print('finite',name,n,doc['screen'],doc['closure'],flush=True)
        for k,b in enumerate(host(cnt)):
            h=choices[k,:b];rows=[]
            fields=host(cp.concatenate((info[h],finite[h],x[h]),axis=1))
            for indices,r in zip(host(ix[h]),fields):
                glass=[self.glass[t] if j<0 else self.labels[j] for t,j in enumerate(indices)]
                rows.append(dict(glass=glass,prediction=dict(zip(META,r)),finite=dict(zip(SENS,r[WAD:])),state=r[WAD+8:]))
            doc['offers'][OPTIONS[k]]=rows
            if rows:print('first',name,OPTIONS[k],rows[0]['glass'],rows[0]['finite'],flush=True)
        return doc

def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    if set(a.slots)!={2,4,5,6,7} or not(1<=a.min_changes<=a.max_changes<=5):raise ValueError('slots')
    raw=read(a.matrix)
    if 'schur' not in raw or raw.get('row_max_error',1.)>1.e-9:raise RuntimeError('incomplete reference')
    e=Tree(raw,a)
    doc=dict(params=vars(a),device=ident(),official=False,base=raw['params']['source'],catalogue=e.labels,
           screen_desc='total negative crossing negative_held ray_ok approx_feasible proxy_better both',
           fields=META+SENS,arms={})
    H,J,doc['check']=e.model(raw,a.compare)
    save(a.out,doc)
    for name in a.arms:
        doc['arms'][name]=e.search(H if name=='lagrange' else J,name)
        save(a.out,doc)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--matrix',default='runs/w6morse2.json')
    p.add_argument('--compare',default='runs/w6morse3.json')
    p.add_argument('--out',required=True)
    p.add_argument('--order',nargs=4,type=int,default=[7,9,6,8])
    p.add_argument('--slots',nargs=5,type=int,default=[7,5,4,6,2])
    p.add_argument('--arms',choices=('lagrange','gn'),nargs='+',default=['lagrange','gn'])
    p.add_argument('--prices',type=float,nargs='+',default=[3.e-6,2.e-5,1.5e-4,1.e-3])
    p.add_argument('--cutoff',type=float,default=1.15)
    p.add_argument('--damping',type=float,default=0.)
    for opt,value in [('rim',16),('min-changes',3),('max-changes',5),('take',14),('width',64),('sweeps',12),('fix',3)]:
        p.add_argument('--'+opt,type=int,default=value)
    p.set_defaults(portion=1.)
    main(p.parse_args())
