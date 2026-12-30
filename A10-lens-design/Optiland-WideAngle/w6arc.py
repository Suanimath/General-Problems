"""A moving quadratic material model with jets at two physical/relaxed anchors.
All optics, derivatives, interpolation, search and decisions on FP64 CUDA.
"""
from pathlib import Path
import time,argparse
from w6gpu import cp,read,save,upload,get,pulse,ident,NZ,NV
from w6border import mat,arrayint,F
from w6tree import Tree
from w6search import book
from w6guide import probe
from w6fit import Fit
from w6blank import adapt,controls
from w6morse import host,maximum,asym,sym
from w6opt import Solver

KEYS='t projected_t predicted regularized span norm_inf price weighted_norm changed cost_closure lift_closure axial'.split()
MODES=['pilot','unwrapped','joint','raw_schur']
def dot(A,x):return cp.sum(A*x,axis=-1)
def outer(a,b):return a[:,None]*b[None,:]
def hermite(a,b,c,d,s):
    # Endpoint values a,b and first derivatives c,d.
    j=3.*(b-a)-2.*c-d
    k=2.*(a-b)+c+d
    return a+s*(c+s*(j+s*k)),c+s*(2.*j+s*3.*k)
def quintic(a,b,c,d,e,f,s):
    l=b-a-c-.5*e
    j=d-c-e
    k=f-e
    p=10.*l-4.*j+.5*k
    q=-15.*l+7.*j-k
    r=6.*l-3.*j+.5*k
    return (a+s*(c+s*(.5*e+s*(p+s*(q+s*r)))),
            c+s*(e+s*(3.*p+s*(4.*q+s*5.*r))),
            e+s*(6.*p+s*(12.*q+s*20.*r)))
class Arc(Tree):
    def __init__(self,a,raw):
        self.cfg=a
        if any(r['params']['profile']!='fine' or r['params']['grid']!=256 for r in raw):
            raise ValueError('unmatched references')
        h=('w6pixel.cuh','../o6disp.cuh','w6pull.cuh','w6glass.cuh','w6morse.cuh',
           'w6border.cuh','w6tree.cuh','w6arc.cuh')
        Solver.__init__(self,tuple(a.order),a.rim,guide=True,extra=h,adapt=lambda s:adapt(s,controls('fine')))
        self.labels,self.table=book()
        self.n=n=len(self.labels)
        self.use=cp.zeros(n,cp.int32);total=cp.zeros(1,cp.int32)
        self.K('waUnique',((n+127)//128,),128,self.table,n,self.use,total)
        self.total=total.item()
        self.slots=arrayint(a.slots)-1
        self.glass=raw[0]['glass']
        self.refs=cp.asarray([r['source_lens'] for r in raw],cp.float64)
        self.ref=self.refs[:1]
        Fit.check(None,self.ref,[self.glass],self.labels,self.table)
    def anchor(self,raw,doc):
        self.q=cp.empty((2,48))
        self.z=cp.empty((2,NZ))
        scale=cp.empty_like(self.z)
        test=cp.empty(2);bad=cp.zeros(2,cp.int32)
        self.K('arcBase',(2,),1,self.ref,self.refs,self.q,self.z,scale,test,bad)
        if cp.any(bad).item() or maximum(test)>1.e-8:raise ArithmeticError(('chart',host(test),host(bad)))
        self.val=cp.asarray([r['central']['score'] for r in raw],cp.float64)[:,0].copy()
        self.T=cp.empty((2,NZ,48))
        self.g=cp.empty((2,48))
        self.H=cp.empty((2,48,48))
        doc.update(chart=host(test),anchors=host(self.val),sensitivity=[])
        for j,r in enumerate(raw):
            active=arrayint(r['kkt']['active'])
            A=mat(r['probe_diff'])
            mu=upload(r['kkt']['mu'])
            gg=upload(r['central']['gradient'])-cp.sum(A*mu[:,None],axis=0)
            group=r.get('schur')
            if group is None or self.cfg.prior and j==1:
                hh=mat(r['prior_matrix'] if self.cfg.prior and j==1 else r['lagrangian'])
                group=self.projected(sym(hh),A,active,mat(r['kkt']['null']),0.)
            S=mat(group['response'])
            self.T[j]=S[:NZ]*scale[j,:,None]
            self.H[j]=sym(mat(group['raw']))
            self.g[j]=gg[NZ:]+cp.sum(S[:NZ]*gg[:NZ,None],axis=0)
            doc['sensitivity'].append(dict(closure=group['quality'],geometry=group['geometry']['eigenvalues'],
                       contacts=host(active),start_error=maximum(gg[:NZ]),scale=host(scale[j])))
        self.p=self.q[1]-self.q[0]
        # Dual to the chord in a fixed scaled material metric.
        w=cp.asarray([1.,2.,1.,7.,7.,7.]*8)
        self.u=self.p*w*w/cp.sum((w*self.p)**2)
        if maximum(dot(self.u,self.p)-1.)>1.e-10:raise ArithmeticError('collapsed chord')
        self.dg=dot(self.H,self.p)
        self.df=dot(self.g,self.p)
        self.ddf=dot(self.dg,self.p)
        self.dz=dot(self.T,self.p)
        self.mem=cp.zeros(1)
        doc.update(slope=host(self.df),curvature=host(self.ddf),closure=[])
        for j in range(2):
            _,f,g,H,z,T,r=self.model(cp.asarray(float(j)),'arc')
            expected=[self.val[j],self.g[j],self.H[j],self.z[j],self.T[j]]
            er=cp.stack([cp.max(cp.abs(x-y)) for x,y in zip((f,g,H,z,T),expected)])
            doc['closure'].append(dict(endpoint=host(er),constraints=r))
            if not cp.all(er<1.e-9).item():raise ArithmeticError(doc['closure'])
        print('arc reference',host(self.val),host(self.df),host(self.ddf),doc['closure'],flush=True)
    def model(self,s,method):
        q=self.q[0]+s*self.p
        if method=='arc':
            f,df,ddf=quintic(*self.val,*self.df,*self.ddf,s)
            g,dg=hermite(*self.g,*self.dg,s)
            z,dz=hermite(*self.z,*self.dz,s)
            g=g+(df-dot(g,self.p))*self.u
            dg=dg+(ddf-dot(dg,self.p))*self.u
            A=(1.-s)*self.H[0]+s*self.H[1]
            b=dg-dot(A,self.p)
            H=A+outer(b,self.u)+outer(self.u,b)-dot(b,self.p)*outer(self.u,self.u)
            T=(1.-s)*self.T[0]+s*self.T[1]
            T=T+outer(dz-dot(T,self.p),self.u)
            err=cp.stack([cp.abs(dot(g,self.p)-df),cp.max(cp.abs(dot(H,self.p)-dg)),
                     cp.max(cp.abs(dot(T,self.p)-dz)),cp.max(cp.abs(H-H.T))])
        else:
            j=cp.asarray(0,cp.int32) if method=='real' else cp.asarray(1,cp.int32) if method=='virtual' else (s>.5).astype(cp.int32)
            e=q-self.q[j]
            A=self.H[j];T=self.T[j]
            H=A;g=self.g[j]+dot(H,e)
            f=self.val[j]+.5*dot(g+self.g[j],e)
            z=self.z[j]+dot(T,e)
            err=cp.zeros(4)
        if not cp.all(cp.isfinite(err)&(err<1.e-9)).item():raise ArithmeticError(('jet',host(err)))
        return q,f,g,H,z,T,host(err)

    def seeds(self,t,name,a,rec,verify=False):
        s=cp.asarray(t,cp.float64)
        q,f,v,H,z,T,r=self.model(s,name)
        H=sym(H)+2.*a.axial*outer(self.u,self.u)
        q=cp.ascontiguousarray(q)
        f=f.reshape(1)
        F0=cp.empty((8,self.n,F))
        self.K('arcFeature',((self.n*8+127)//128,),128,self.ref,self.table,self.use,self.n,
           q,cp.ascontiguousarray(v),H,cp.ascontiguousarray(T),F0)
        pulse()
        entry=dict(t=t,estimate=f.item(),errors=r,routes=[])
        output=[]
        for small in ([True,False] if verify else [False]):
            pkt=self.domains(F0,7 if small else self.n+1)
            if cp.any(pkt[2]<2).item():raise ValueError(('domain',host(pkt[2])))
            for p in a.prices[:1] if small else a.prices:
                # All paths must replace all five virtual entries.
                path,en,stats=self.route(pkt,p,small)
                n=len(path)
                x=cp.empty((n,NV));idc=cp.empty((n,8),cp.int32)
                checks=cp.empty((n,12));bad=cp.zeros(1,cp.int32)
                self.K('arcLift',((n+63)//64,),64,self.ref,self.table,self.n+1,self.slots,
                    pkt[0],pkt[1],cp.ascontiguousarray(z),cp.ascontiguousarray(T),
                    cp.ascontiguousarray(v),H,self.u,path,n,p,en,f,s.reshape(1),a.axial,x,idc,checks,bad)
                pulse()
                if bad.item():raise ArithmeticError(('arcLift',bad.item()))
                stats.update(cost=maximum(checks[:,9]),geometry=maximum(checks[:,10]))
                if small:entry['test']=stats
                else:
                    entry['routes'].append(stats);output.append((x,idc,checks))
            del pkt
        rec['slices'].append(entry)
        return output
    def nominate(self,parts,rec,a):
        x,idx,rows=(cp.concatenate(z,axis=0) for z in zip(*parts))
        n=len(x)
        c=cp.empty((n,16));w=cp.empty_like(c)
        for off in range(0,n,48):
            b=slice(off,off+48)
            self.K('setguide',(1,),1,2)
            _,_,w[b]=self.evaluate(x[b])
            self.K('setguide',(1,),1,0)
            _,_,c[b]=self.evaluate(x[b])
            pulse()
        counts=cp.zeros(6,cp.int32);rank=cp.full((4,n),1.e80)
        self.K('arcRank',((n+63)//64,),64,n,rows,c,w,a.moves,rank,counts)
        selection=cp.full((4,a.take),-1,cp.int32);num=cp.zeros(4,cp.int32)
        self.K('wtChoose',(4,),1,n,rank,idx,a.take,selection,num)
        pulse(force=True)
        rec.update(n=n,tally=host(counts),offers={},diagnostics=host(rows),
             tuples=host(idx),pilot=host(cp.where(cp.isfinite(c),c,-1.)),
             warm=host(cp.where(cp.isfinite(w),w,-1.)))
        print('arc votes',n,rec['tally'],host(num),flush=True)
        for j,k in enumerate(MODES):
            picks=selection[j,:num[j].item()]
            data=[]
            if len(picks):
                for p,i,l,y,yy,state in zip(host(rows[picks]),host(idx[picks]),host(picks),
                        host(c[picks]),host(w[picks]),host(x[picks])):
                    ids=[self.glass[m] if a<0 else self.labels[a] for m,a in enumerate(i)]
                    data.append(dict(pool_index=l,glass=ids,prediction=dict(zip(KEYS,p)),
                            finite={'proxy':y[8],'slack':y[10],'guide':yy[8]},state=state))
                Fit.check(None,x[picks],[d['glass'] for d in data],self.labels,self.table)
                print(k,data[0]['glass'],data[0]['finite'],flush=True)
            rec['offers'][k]=data
def main(a):
    if Path(a.out).exists():raise FileExistsError(a.out)
    raw=[read(a.matrix),read(a.relaxed)]
    time0=time.monotonic()
    e=Arc(a,raw)
    doc=dict(params=vars(a),device=ident(),official=False,arms={},catalogue=e.labels,
             metrics=KEYS,tally_names='min_changes rays feasible slack_002 slack_02 slack_06'.split())
    e.anchor(raw,doc)
    for name in a.arms:
        parts=[];rec=dict(slices=[])
        t=time.monotonic()
        for j,s in enumerate(a.slices):
            parts+=e.seeds(s,name,a,rec,j==0)
        e.nominate(parts,rec,a)
        rec['wall']=time.monotonic()-t
        doc['arms'][name]=rec
        doc.update(wall=time.monotonic()-time0)
        save(a.out,doc)
        del parts
        cp.get_default_memory_pool().free_all_blocks()
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--matrix',default='runs/w6contact1.json')
    p.add_argument('--relaxed',default='runs/w6rail2.model.json')
    p.add_argument('--out',required=True)
    p.add_argument('--slices',nargs='+',type=float,default=[.19,.38,.62,.81])
    p.add_argument('--arms',nargs='+',choices=('real','virtual','nearest','arc'),default=['nearest','arc'])
    p.add_argument('--prices',nargs='+',type=float,default=[3.e-5,2.e-4])
    p.add_argument('--axial',type=float,default=.00065)
    p.add_argument('--prior',action='store_true')
    p.add_argument('--order',type=int,nargs=4,default=[7,9,6,8])
    p.add_argument('--rim',type=int,default=16)
    p.add_argument('--width',type=int,default=48)
    p.add_argument('--sweeps',type=int,default=6)
    p.add_argument('--cutoff',type=float,default=.90)
    p.add_argument('--moves',type=int,default=2)
    p.add_argument('--take',type=int,default=8)
    p.set_defaults(slots=[5,7,2,6,4],min_changes=5,max_changes=5,portion=1.)
    main(p.parse_args())
