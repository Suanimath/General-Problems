"""Counterfactual optical-depth sweep on fixed light paths (CUDA).
A spectrum's extinction without its index is *not* an eligible material.
The cache is verified by independent full optical propagation using the
same quadrature, registrations, interlocks and single reference plane.
"""
import argparse,time
from pathlib import Path
from w6gpu import cp,ident,pulse,save,getstate,QKEYS,NV,NC,NY,get
from w6search import book
from w6opt import Solver

def adapt(x):
    for a,b in (
        ('struct Hit {double x,y,u,v,s,logA;};','struct Hit {double x,y,u,v,s,logA,distance[8];};'),
        ('if((p&1)||p==6)atten+=L.al[3*((p-1)>>1)+w]*t;',
         'if((p&1)||p==6){int f=(p-1)>>1;atten+=L.al[3*f+w]*t;ell[f]=t;}'),
        ('double cs,sn; sincos(PI/180.*angle','double ell[8]={};double cs,sn; sincos(PI/180.*angle'),
        ('hit={x+t*i,y+t*j,i,j,op+t,-.5*atten};','hit={x+t*i,y+t*j,i,j,op+t,-.5*atten};for(int u0=0;u0<8;u0++)hit.distance[u0]=ell[u0];')):
        if x.count(a)!=1:raise ValueError('flux adaptation '+a)
        x=x.replace(a,b)
    return x
class Flux(Solver):
    def __init__(self,orders=(10,12,8,10)):
        super().__init__(orders,rim=32,extra=('w6glass.cuh','w6flux.cuh'),adapt=adapt)
    def cache(self,s):
        K=self.K
        _,_,base=self.evaluate(s)
        env=cp.zeros((1,self.env_size))
        ref=cp.empty((12,6))
        wave=cp.empty((12,self.np,2))
        E=cp.empty(12)
        pairs=cp.empty((24,2,self.nq,2))
        blend=cp.empty(24)
        K('launch',(1,13),self.wt,s,self.xy,env,ref,wave)
        K('energy',(1,12),self.wt,self.ops,self.mass,wave,E)
        K('pairs',(1,24),self.wt,self.ops,self.mass,wave,E,ref,pairs,blend,env)
        ell=cp.empty((12,self.np,8));errors=cp.empty((12,self.np))
        bad=cp.zeros(1,cp.int32)
        K('flengths',(12,),self.wt,s,self.xy,ell,errors,bad)
        terms=cp.empty((12,5,self.nq,10))
        K('fterms',(5,12),self.wt,ell,self.ops,self.mass,wave,pairs,E,ref,terms)
        pulse(force=True)
        if bad.get().tolist()[0] or base[0,11].item():raise ValueError('invalid baseline')
        return terms,E,base,cp.max(errors).item()
    def survey(self,key,a):
        s,_=self.init([getstate(key)])
        T,E,base,err=self.cache(s)
        labels,cat=book();n=len(labels)
        K=self.K
        ok=cp.empty(n,cp.int32)
        K('usable',((n+127)//128,),128,cat,n,ok,1)
        count=49+8*n
        delta=cp.empty((512,24));z=cp.empty((512,12,5));score=cp.empty((count,4))
        for off in range(0,count,512):
            b=min(512,count-off)
            K('fdelta',(b,),32,s,cat,n,a.h,b,off,delta)
            K('fscore',(b,12),256,T,E,delta,z)
            K('fagg',((b+127)//128,),128,z,base,score[off:],b)
            pulse()
        derivs=cp.empty((24,3))
        K('fderiv',(1,),32,score,a.h,derivs)
        rec=cp.zeros((8,4,a.keep,10))
        ids=cp.empty((8,4,a.keep),cp.int32)
        self.mod.get_function('fselect')((8,4),(32,),
             (s,cat,cp.int32(n),ok,score,cp.int32(a.keep),rec,ids),shared_mem=n*8)
        test=cp.empty((32,NV))
        K('fdirect',(32,),1,s,cat,ids,a.keep,test)
        _,_,q=self.evaluate(test)
        check=cp.empty(32)
        K('ferrors',(1,),32,q,ids,a.keep,score,n,check)
        pulse(force=True)
        result=dict(reference=dict(zip(QKEYS,get(base[0]))),zero=get(score[0]),max_abs_cache_error=cp.max(check).item(),
            max_abs_log_error=err,gradients=derivs.get().tolist(),arms=[])
        if result['max_abs_cache_error']>1.e-10 or err>1.e-10:raise ValueError('invalid depth cache')
        sr=rec.get().tolist()
        for i,views in enumerate(ids.get().tolist()):
            rows=[[dict(material=labels[k],values=sr[i][j][t]) for t,k in enumerate(ids0) if k>=0]
                  for j,ids0 in enumerate(views)]
            result['arms'].append(rows)
            print('position',i+1,[(y[0]['material'],y[0]['values'][2]) if y else None for y in rows],flush=True)
        return result
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['KWp3'])
    p.add_argument('--out',required=True)
    p.add_argument('--keep',type=int,default=6)
    p.add_argument('--h',type=float,default=2.e-5)
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    t=time.monotonic()
    doc=dict(device=ident(),args=vars(a),diagnostic_only=True,official=False,states={},
        material='Only absorption changed. The three actual indices remain fixed.',
        gradient_fields='score_gradient diagonal_hessian min_mean_bulk_gradient',
        max_index_distances=[1.e-10,.015,.085,'any'],
        row='score flux delta worst_MTF delta_n_FdC delta_absorption_FdC')
    solver=Flux()
    for key in a.source:
        doc['states'][key]=solver.survey(key,a)
        doc['wall_s']=time.monotonic()-t
        save(a.out,doc)
if __name__=='__main__':main()

