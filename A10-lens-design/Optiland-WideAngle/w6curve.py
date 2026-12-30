"""GPU-only second variation along the constrained GN material lift.
Run from the wide-angle project using ../o6submit.sh. No host ranking.
"""
import argparse,time
from pathlib import Path
from w6gpu import cp,FLAGS,ident,pulse,get,save,getstate,unpack,NZ,NC,NV,QKEYS
from w6search import Search,book,MS,MP,SLOTS
NTR=465
NOPT=45
CHECK='GN_quadratic predicted_curved norm2 distance_price x_norm slack mu_min linear derivative_test GN_curvature lagrangian_curvature direct_curvature h pass_stencil raw_score raw_slack fail min_flux'.split()
class Curve(Search):
    def __init__(self):
        super().__init__()
        ray=Path('w6ray.cuh').read_text().split('KERNEL void init0')[0]
        spec=Path('w6glass.cuh').read_text().split('KERNEL void spectrum')[0]
        self.aux=cp.RawModule(code=ray+'\n'+spec+'\n'+Path('w6curve.cuh').read_text(),
                     options=FLAGS+('--Ofast-compile=mid',))
    def auxk(self,name,grid,block,*args):
        key='curve_'+name
        if key not in self.func:self.func[key]=self.aux.get_function(name)
        self.call(key,grid,block,*args)
    def stencil2(self,a,s,r0,c0,mu,X,Q):
        U=self.auxk
        h=cp.empty(MP)
        U('scales6',(1,),32,X,a.h,h)
        val=cp.empty(8*NTR)
        bad=cp.empty(8*NTR,cp.int32)
        for start in range(0,8*NTR,96):
            count=min(8*NTR-start,96)
            states=cp.empty((count,NV))
            U('offsets6',((count+31)//32,),32,start,count,s,X,h,states)
            r,c,y=self.evaluate(states)
            U('collapse6',(count,),128,self.nr,r0,c0,mu,r,c,y,val[start:],bad[start:])
            pulse()
        diag=cp.empty((NTR,6))
        Q1=Q.copy()
        U('curve_matrix6',(NTR,),1,Q,h,val,bad,a.scale,a.eps,Q1,diag)
        report=cp.empty(6)
        U('curve_review6',(1,),1,diag,NTR,report)
        pulse(force=True)
        print('2nd variation',get(report),flush=True)
        return Q1,dict(steps=get(h),variation=diag.get().tolist(),
              terms='GN coarse fine added accepted invalid'.split(),
              summary=dict(zip('norm_GN norm_fine norm_difference norm_applied rejected invalid'.split(),get(report))),
              pulled_GN=Q.get().tolist(),pulled_model=Q1.get().tolist())
    def search(self,a,key,src,doc):
        t0=time.monotonic()
        U=self.auxk
        labels,cat=book()
        n=len(cat)
        if not src.get('glass') or None in src['glass']:raise ValueError('Physical anchor only')
        s,_=self.init([src])
        r0,c0,y0=self.evaluate(s)
        Q0,X,C,A,info,failed=self.response(s,a.eta,a.price,1,retain=True)
        mu=self.unreduced[-1][0,0,NZ:NZ+NC].copy()
        ok=cp.empty(n,cp.int32);cnt=cp.empty(2)
        self.K('usable',((n+127)//128,),128,cat,n,ok,int(a.extended))
        self.K('census',(1,),256,ok,n,failed,1,cnt)
        valid,err=get(cnt)
        if err:raise RuntimeError('bad anchor derivatives')
        print('anchor',key,get(y0[0]),get(info[0]),valid,flush=True)
        Q1,data=self.stencil2(a,s,r0,c0,mu,X,Q0)
        data.update(anchor=key,quality=dict(zip(QKEYS,get(y0[0]))),contacts=get(mu),KKT=get(info[0]),
                    n_usable=valid,two_scale_evals=8*NTR,models=[])
        tab=cp.empty((5,n,8+NZ))
        for label,Q in zip(('GN','projected_Lagrangian'),(Q0,Q1)):
            U('entries6',((n+127)//128,5),128,s,cat,n,ok,Q,X,tab)
            counts=cp.zeros(NOPT,cp.uint64)
            pool=cp.empty((NOPT,n,2))
            U('enumerate6',(n,15),128,n,tab,Q,a.trust,a.fee,pool,counts)
            pulse(force=True)
            ids=cp.empty((NOPT,4),cp.int32)
            val=cp.empty(NOPT)
            U('curve_top6',(NOPT,),128,n,pool,ids,val)
            rank=cp.empty(NOPT,cp.int32)
            U('curve_order6',(1,),1,NOPT,val,ids,rank)
            lenses=cp.empty((NOPT*3,NV))
            h=cp.empty(NOPT)
            U('curve_lens6',(NOPT,),3,s,n,tab,ids,cat,lenses,h)
            _,c,y=self.evaluate(lenses)
            log=cp.empty((NOPT,len(CHECK)))
            U('curve_diag6',(NOPT,),1,n,tab,ids,h,Q0,Q1,c0,y0,mu,c,y,C,A,a.eta,a.price,a.fee,log)
            pulse(force=True)
            order=rank.get().tolist()
            rows=ids.get().tolist()
            data['models'].append(dict(label=label,ids=rows,score=get(val),counts=counts.get().tolist(),
                   order=order,checks=log.get().tolist()))
            print(label,'pair',key,order[:3],flush=True)
            for loc in order[:a.keep]:
                if loc<0:continue
                i,j,p,q=rows[loc]
                glass=list(src['glass']);glass[SLOTS[i]]=labels[p];glass[SLOTS[j]]=labels[q]
                rec=dict(anchor=key,model=label,row=loc,glass=glass,prediction=dict(zip(CHECK,get(log[loc]))),
                         schur=unpack(get(lenses[3*loc+2])))
                doc['proposals'].append(rec)
                print(label,loc,labels[p],labels[q],rec['prediction']['GN_quadratic'],
                      rec['prediction']['predicted_curved'],rec['prediction']['direct_curvature'],flush=True)
        data['wall_s']=time.monotonic()-t0
        doc['results'].append(data)
        save(a.out,doc)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--source',nargs='+',default=['KWp3'])
    p.add_argument('--h',type=float,default=.0016)
    p.add_argument('--eta',type=float,default=3.e-7)
    p.add_argument('--price',type=float,default=2.e-7)
    p.add_argument('--fee',type=float,default=2.e-6)
    p.add_argument('--trust',type=float,default=1.6)
    p.add_argument('--eps',type=float,default=.055)
    p.add_argument('--scale',type=float,default=1.)
    p.add_argument('--keep',type=int,default=15)
    p.add_argument('--extended',action='store_true')
    p.add_argument('--out',required=True)
    a=p.parse_args()
    if Path(a.out).exists():raise FileExistsError(a.out)
    doc=dict(hardware=ident(),settings=vars(a),official=False,results=[],proposals=[],fields=CHECK)
    print('W6 curve',doc,flush=True)
    run=Curve()
    for key in a.source:run.search(a,key,getstate(key),doc)
if __name__=='__main__':main()
