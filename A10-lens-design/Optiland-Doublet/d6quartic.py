"""Material jets for a real-glass negative-positive doublet.
CUDA-only; no host ranking, tracing, quadrature, finite differences or solves.
"""
import argparse,json
from pathlib import Path
from d6gpu import cp,pulse,host,transfer,ints,alloc,ident,launch,run
from d6jet import Switch,approx
from d6split import EXTRA_FLAGS
import d6gpu as d
import d6gpu_atlas as atlas
import d6restart
def maximum(a):return cp.max(cp.abs(a)).item()
class Jet:
    def __init__(self,a):
        self.a=a
        seed=Path('d6gpu_seed.cu').read_text()
        code=seed[seed.index('extern "C" __global__ void samples6'):seed.index('struct Matrix6')]
        self.mod=cp.RawModule(code=code+'\n'+Path('d6quartic.cu').read_text(),
                              options=EXTRA_FLAGS,backend='nvrtc')
        self.P=cp.empty((1+a.nr*(a.na+1),3))
        n=len(self.P)
        self.K('samples6',((n+127)//128,),128,a.nr,a.na,0,1.,0,n,self.P)
        if maximum(cp.sum(self.P[:,2])-1.)>1.e-12:raise ArithmeticError('normalization')
        self.mi=alloc((210,7))
        self.roots=cp.empty((534,12))
        self.basic=cp.empty((78,12))
        self.K('qAxes',(1,),128,self.basic)
        self.err=cp.zeros(1,cp.int32)
        self.calls=0
        pulse()
    def K(self,name,grid,nt,*args):
        a=tuple(cp.int32(k) if type(k)==int else cp.float64(k) if type(k)==float else k for k in args)
        self.mod.get_function(name)(grid,(nt,),a)
    def verify(self,tag):
        pulse()
        if self.err.item():raise ArithmeticError((tag,self.err.item()))
    def calc(self,x,g,D,distinct=False):
        n=len(D)
        stats=cp.empty((n,3,3,5));f=cp.empty((n,5));focus=cp.empty_like(f)
        for k in range(0,n,96):
            num=min(96,n-k)
            self.K('qBundle',(num,3),128,x[k:] if distinct else x,g[k:] if distinct else g,
                   D[k:],self.P,len(self.P),stats[k:],self.err,int(distinct))
            pulse()
        self.K('qObjective',((n+127)//128,),128,stats,n,f,focus,self.err)
        self.calls+=n
        self.verify('target')
        return f,focus
    def center(self,x,g,baseline):
        f,o=self.calc(x,g,self.basic)
        fit=cp.empty(236)
        self.K('qFitShape',(1,),1,f,fit,self.err)
        self.verify('positive pivot')
        self.K('qPrepare',(5,),128,fit,self.roots,self.mi)
        v,off=self.calc(x,g,self.roots)
        Y=cp.empty((21,12));r=cp.empty(210);coeff=cp.empty(210)
        err=cp.empty((210,5))
        self.K('qBend',(1,),32,fit,f,v,self.mi,Y,self.err)
        self.K('qLiftValues',(2,),128,v,self.mi,self.roots,Y,r,self.err)
        self.K('qPolynomial',(2,),128,v,r,self.mi,coeff)
        self.K('qRecover',(2,),128,v,r,self.roots,self.mi,coeff,err)
        self.verify('tensor')
        rec=dict(central=host(f[0,0]),focus_shift_mm=host(o[0,0]),score_error=maximum(f[:,0]-baseline),
              f0_invariance=maximum(v[:,0]-baseline),hessian=host(fit[:144].reshape(12,12)),
              response=host(fit[180:216].reshape(6,6)),gradient=host(fit[216:228]),checks=host(fit[228:]),
              reproduction=host(cp.max(cp.abs(err),axis=0)),coeff=host(coeff),bend=host(Y))
        if not (rec['score_error']<2.e-8 and rec['f0_invariance']<2.e-8 and maximum(err)<3.e-7):
            raise ArithmeticError(('calibration',rec['central'],rec['score_error'],rec['f0_invariance'],rec['reproduction']))
        return rec,fit,Y,coeff
    def holdout(self,rec,x,g,fit,Y,coeff,values,X,G):
        n=len(values);stat=cp.empty((n,8));dirs=cp.empty((n,12));curves=cp.empty((n,6))
        self.K('qCross',(1,),32,g,G,values,n,self.mi,coeff,Y,fit,stat,dirs,curves,X,x)
        pulse()
        rec['archived_endpoints']=host(stat)
        rec['direction_checks']=[]
        # Straight lifted paths. Their fourth coefficient differs from
        # optimum-path fourth order by the quadratic shape correction.
        v,_=self.calc(x,g,dirs)
        X1=cp.empty((n,9));G1=cp.empty((n,6))
        for t in cp.asarray([.005,-.005,.02,-.02]):
            self.K('qPathTest',(1,),32,dirs,t.reshape(1),x,g,n,X1,G1)
            rhs,_=self.calc(X1,G1,cp.zeros_like(dirs),True)
            powers=cp.stack((cp.ones_like(t),t,t*t,t*t*t,t*t*t*t))
            partial=cp.cumsum(v*powers[None,:],axis=1)
            rec['direction_checks'].append(dict(scale=t.item(),abs_error_by_degree=host(cp.max(
                 cp.abs(partial-rhs[:,:1]),axis=0))))
    def catalog(self,a,n,cat,valid,omit,x,g,fit,Y,coef):
        L=a.pairs
        left=cp.empty((n,38));right=cp.empty_like(left);matrix=cp.empty((n,70))
        self.K('qTables',((n+127)//128,),128,cat,n,g,self.mi,coef,left,right,matrix)
        pulse()
        best=alloc((2,L));counts=cp.zeros(5,cp.int32)
        self.K('qScreen',(L,),128,cat,n,valid,omit,len(omit),left,right,matrix,L,a.radius,
            a.reg,a.bound,(n*n+L-1)//L,cp.uint32(a.salt),best,counts)
        pulse()
        if counts[4].item():raise ArithmeticError(('empty stratum',host(counts)))
        X=cp.empty((2*L,9));G=cp.empty((2*L,6));I=alloc((2*L,2));sl=alloc(2*L)
        log=cp.empty((2*L,14))
        self.K('qPicks',((2*L+63)//64,),64,cat,n,g,x,fit,self.mi,coef,Y,left,right,matrix,
              best,L,a.reg,a.bound,a.bend,int(a.zero),X,G,I,sl,log,self.err)
        self.verify('proposal')
        if not (maximum(G-cat[I].reshape(-1,6))==0. and cp.all(cp.isfinite(X)).item()):
            raise ValueError('unknown glass')
        record=dict(counts=host(counts),matched=host(cp.sum(best[0]==best[1])),
             predicted=host(log),min_rank=host(cp.min(log[:,8].reshape(2,L),axis=1)),
             min_2=host(cp.min(log[:,6].reshape(2,L),axis=1)),min_4=host(cp.min(log[:,7].reshape(2,L),axis=1)),
             reduced=host(cp.sum(log[:,9].reshape(2,L)<1.,axis=1)),factor_error=maximum(log[:,12]))
        return record,X,I,sl
def main(a):
    name=a.name
    if not name.startswith('d6gpu_') or '/' in name:raise ValueError(name)
    tmp=Path('runs')/(name+'.partial')
    if tmp.exists() or tmp.with_suffix('.json').exists():raise FileExistsError(name)
    if not 4<=len(a.check)<=32 or len(a.anchors)!=4:raise ValueError('4 cohorts required')
    names,cat,ban,old,base,idx,slots,physical,ref=d.inputs()
    labels=[*a.anchors,*a.check]
    doc=dict(device=ident(),params=vars(a),start=atlas.CLOCK(),official=False,
        anchors=d.ANCHORS,groups=['tangent2','curved4'],meters=atlas.METERS,models=[],stages=[],
        catalog_names=names,sources=labels,checks='scaled_min_pivot inverse_error tangent_error relative_tangent_error max_gradient newton_length newton_decrease tangent_max',
        cross='radius measured quadratic quartic err2 err4 max_geometry_error_linear max_geometry_error_quadratic',
        counts='index_order_pass in_radius predicted_better2 predicted_better4 failed_strata',
        columns='zeroth first second third fourth radius quadratic quartic capped_score fraction tangent_norm bend_norm contraction_error bend_used')
    def save():
        pp=tmp.with_suffix('.pending')
        with pp.open('x') as f:f.write(json.dumps(doc,allow_nan=False)+'\n')
        pp.replace(tmp)
    models=[d.read('models/'+k+'.json') for k in labels]
    reports=[d.read('models/'+k+'.report.json') for k in labels]
    if any(m['slot']!=10 for m in models) or any(not r['eligible'] for r in reports):
        raise ValueError('expected eligible front planes')
    X=transfer([m['z'] for m in models])
    ab=ints([[names.index(k) for k in m['ids']] for m in models])
    G=cat[ab].reshape(-1,6);score=transfer([r['score'] for r in reports])
    e=Jet(a);n=len(names);use=alloc(n);cnt=cp.zeros(1,cp.int32)
    e.K('unique6',((n+127)//128,),128,cat,n,ban,use,cnt)
    doc.update(unique=cnt.item(),catalog_ids=host(ab))
    old_rows=[]
    if a.resume:
        prev=json.loads(Path(a.resume).read_bytes())
        if prev['catalog_names']!=names or prev['sources']!=labels:raise ValueError('resume schema')
        if any(v!=prev['params'][k] for k,v in vars(a).items() if k not in ('name','resume','scan')):
            raise ValueError('different experiment')
        doc['reused']=a.resume
        old_rows=prev['models']
    keep=[]
    for j in range(4):
        if j<len(old_rows):
            rec=old_rows[j]
            y=transfer(rec['seeds']);i=ints(rec['index']);s=ints(rec['slot'])
            if i.shape!=(2*a.pairs,2) or y.shape!=(2*a.pairs,9):raise ValueError('checkpoint size')
            if not (cp.all(s==10)&cp.all((i>=0)&(i<n))&cp.all(cp.isfinite(y))).item():
                raise ArithmeticError('resume')
        else:
            t=atlas.CLOCK()
            rec,m,Y,c=e.center(X[j],G[j],score[j])
            e.holdout(rec,X[j],G[j],m,Y,c,score,X,G)
            report,y,i,s=e.catalog(a,n,cat,use,G[:a.omit],X[j],G[j],m,Y,c)
            rec.update(candidates=report,start=t,end=atlas.CLOCK(),seeds=host(y),index=host(i),slot=host(s))
            print('quartic',labels[j],rec['central'],rec['checks'],rec['reproduction'],report['counts'],
                report['min_2'],report['min_4'],report['matched'],flush=True)
        keep.append((y,i,s));doc['models'].append(rec)
        doc.update(new_taylor_directions=e.calls)
        save()
    T,I,sl=(cp.concatenate(v,axis=0) for v in zip(*keep))
    doc.update(seed_states=host(T),index=host(I),slots=host(sl),picked=atlas.CLOCK())
    save()
    print('screened',tmp,flush=True)
    if not a.scan:d6restart.main(tmp,a.name+'_fit')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('name')
    p.add_argument('--anchors',nargs=4,default=['d5_bestApex','d5_bphUpper','d5_bestSixAll','d5_bestStrip'])
    p.add_argument('--check',nargs='+',default=['d5_bestRing','d5_bestSize','r3fit90105','d5_bestOpen'])
    p.add_argument('--resume')
    p.add_argument('--scan',action='store_true')
    p.add_argument('--bend',type=int,choices=[-1,0,1],default=-1)
    p.add_argument('--omit',type=int,choices=[0,2,4,8],default=4)
    p.add_argument('--zero',action='store_true')
    for k,v in [('radius',2.45),('reg',.000045),('bound',.0018)]:p.add_argument('--'+k,type=float,default=v)
    p.add_argument('--charts',nargs=4,type=int,choices=[10],default=[10]*4)
    for k,v in [('warm',38),('fine',28),('final',25),('pairs',24),('salt',65923),
                  ('nr',8),('na',16)]:
        p.add_argument('--'+k,type=int,default=v)
    a=p.parse_args()
    if not 4<=a.pairs<=96 or not 2<=a.nr<=16 or not 4<=a.na<=64:raise ValueError('quotas')
    main(a)
